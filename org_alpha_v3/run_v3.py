"""Expanding-window organizational return ranking. All results exploratory."""
import argparse, copy, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t as student_t
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from build_panel import ROLECOLS
import torch
from torch import nn
torch.set_num_threads(1)

def graph(g):
 r=g[ROLECOLS].to_numpy(np.float32); l=g.level.fillna(7).to_numpy(int); levels=np.eye(8,dtype=np.float32)[l]; x=np.c_[r,levels]; a=np.zeros((len(g),len(g)),np.float32)
 # Each subordinate with known level gets unit mass across nearest more-senior known level.
 for j,k in enumerate(l):
  upper=l[(l<k)&(l<7)] if k<7 else np.array([])
  if len(upper):
   ix=np.flatnonzero(l==upper.max());a[ix,j]=1/len(ix)
 return x,a,g.node_id.to_numpy(),l

def composition(g):
 x,a,ids,l=g; n=len(x);r=x[:,:len(ROLECOLS)];return np.r_[x.mean(0), (r.T@x[:,-8:]/n).ravel(),(l<7).mean(),(l[l<7].max()-l[l<7].min()) if (l<7).any() else 0]

def change(g,p):
 x,a,ids,l=g;z,b,pids,pl=p; old={v:j for j,v in enumerate(pids)};now={v:j for j,v in enumerate(ids)}; join=np.array([j for j,v in enumerate(ids) if v not in old],int);leave=np.array([j for j,v in enumerate(pids) if v not in now],int);keep=np.array([j for j,v in enumerate(ids) if v in old],int);pk=np.array([old[ids[j]] for j in keep],int); known=(l[keep]<7)&(pl[pk]<7)
 roles=len(ROLECOLS); r=x[:,:roles];q=z[:,:roles]; changed=np.abs(r[keep]-q[pk]); return np.r_[len(join)/len(x),len(leave)/len(z),np.log(len(x)/len(z)),np.sum(l[keep][known]<pl[pk][known])/len(z),np.sum(l[keep][known]>pl[pk][known])/len(z),r[join].sum(0)/len(x),q[leave].sum(0)/len(z),changed.sum(0)/len(z),r.mean(0)-q.mean(0),float(set(ids[l==0])!=set(pids[pl==0]))]

def edges(g):
 x,a,ids,l=g;r=x[:,:len(ROLECOLS)];return ((r.T@a@r)/max(1,a.sum())).ravel()

def cross_ic(y,p,d):
 vals=[]
 for date in np.unique(d):
  j=d==date;v=spearmanr(y[j],p[j]).statistic if j.sum()>4 and np.std(p[j])>0 else 0.; vals.append(0. if not np.isfinite(v) else v)
 return float(np.mean(vals))

def ridge_select(X,y,tr,va,te,dates,raw=False,base_dim=None):
 # Train-only scaling; separate organizational shrinkage via fixed block multiplier.
 sc=StandardScaler().fit(X[tr]);Z=sc.transform(X).clip(-8,8);best=None
 if base_dim is not None:Z[:,base_dim:]/=3 # 9x effective penalty for organizational block
 for alpha in [10,100,1000,10000,100000]:
  fit=Ridge(alpha=alpha,solver='lsqr',tol=1e-4).fit(Z[tr],y[tr]);v=fit.predict(Z[va]);metric=cross_ic(y[va],v,dates[va]);
  if best is None or metric>best[0]:best=(metric,alpha)
 # Refit on both previously available training and validation observations.
 tv=np.r_[tr,va];sc=StandardScaler().fit(X[tv]);Z=sc.transform(X).clip(-8,8)
 if base_dim is not None: Z[:,base_dim:]/=3
 fit=Ridge(alpha=best[1],solver='lsqr',tol=1e-4).fit(Z[tv],y[tv]);return fit.predict(Z[te]),best[1]

class Encoder(nn.Module):
 def __init__(self,d):
  super().__init__();self.lin=nn.Linear(d,16);self.msg=nn.ModuleList([nn.Linear(48,16),nn.Linear(48,16)])
 def forward(self,x,a,m):
  h=torch.relu(self.lin(x))*m
  for layer in self.msg:
   incoming=a.transpose(1,2)@h;out=(a@h)/a.sum(2,keepdim=True).clamp_min(1);h=torch.relu(layer(torch.cat([h,incoming,out],-1)))*m
  ceo=x[:,:,-8:-7]*m
  return torch.cat([h.sum(1)/m.sum(1), (h*ceo).sum(1)/ceo.sum(1).clamp_min(1),h.masked_fill(m==0,-1e6).amax(1)],1)
class ResidualNet(nn.Module):
 def __init__(self,d,node_dim,kind):
  super().__init__();self.kind=kind
  if kind!='mlp':self.enc=Encoder(node_dim);d+=144
  self.head=nn.Sequential(nn.Linear(d,24),nn.ReLU(),nn.Dropout(.2),nn.Linear(24,1))
 def forward(self,z,g,p):
  if self.kind!='mlp':
   x=self.enc(*g);y=self.enc(*p);z=torch.cat([z,x,y,x-y],1)
  return self.head(z).squeeze(1)

def pack(gs,indices,noedge):
 batch=[gs[i] for i in indices];n=max(len(g[0]) for g in batch);d=batch[0][0].shape[1];x=np.zeros((len(batch),n,d),np.float32);a=np.zeros((len(batch),n,n),np.float32);m=np.zeros((len(batch),n,1),np.float32)
 for j,(r,b,ids,l) in enumerate(batch):
  k=len(r);x[j,:k]=r;m[j,:k]=1
  if not noedge:a[j,:k,:k]=b
 return tuple(torch.from_numpy(v) for v in (x,a,m))

def neural(X,res,base,target,tr,va,te,dates,gs,ps,kind,seed,epochs):
 torch.manual_seed(seed);rng=np.random.default_rng(seed);sc=StandardScaler().fit(X[tr]);Z=torch.tensor(sc.transform(X).clip(-8,8),dtype=torch.float32);Y=torch.tensor(np.nan_to_num(res),dtype=torch.float32);net=ResidualNet(X.shape[1],gs[0][0].shape[1],kind);opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.03);best=None;stale=0
 def batches(j):return np.array_split(j,max(1,int(np.ceil(len(j)/128))))
 def f(j):return net(Z[j],None if kind=='mlp' else pack(gs,j,kind=='noedge'),None if kind=='mlp' else pack(ps,j,kind=='noedge'))
 def predict(j):
  net.eval()
  with torch.no_grad():return torch.cat([f(k) for k in batches(j)]).numpy()
 for ep in range(epochs):
  net.train()
  for j in batches(rng.permutation(tr)):
   opt.zero_grad();loss=nn.functional.mse_loss(f(j),Y[j]);loss.backward();opt.step()
  v=predict(va);loss=float(np.mean((v-res[va])**2))
  if best is None or loss<best[0]-1e-6:best=(loss,copy.deepcopy(net.state_dict()));stale=0
  else:stale+=1
  if stale>=3:break
 net.load_state_dict(best[1]);v=predict(va);p=predict(te);weight=max([0,.25,.5,1.],key=lambda w:cross_ic(target[va],base[va]+w*v,dates[va]));return base[te]+weight*p,weight

def run(a):
 data=Path(a.data);out=Path(a.out);out.mkdir(parents=True,exist_ok=True);panel=pd.read_csv(data/'panel.csv',dtype={'firm_id':str},parse_dates=['date','prior_date','label_end']);nodes=pd.read_csv(data/'detailed_nodes.csv.gz',dtype={'firm_id':str,'node_id':str},parse_dates=['date']);graphs={key:graph(g) for key,g in nodes.groupby(['firm_id','date'],sort=False)};print('Loaded',len(graphs),'graphs',flush=True);outputs=[];params=[]
 for h in a.horizons:
  d=panel[panel.horizon.eq(h)].reset_index(drop=True);dates=d.date.to_numpy();ends=d.label_end.to_numpy();y=d.y.to_numpy();target=(d.groupby('date').y.rank(method='average',pct=True)-.5).to_numpy();gs=[graphs[(r.firm_id,r.date)] for r in d.itertuples()];ps=[graphs[(r.firm_id,r.prior_date)] for r in d.itertuples()];F=d[[c for c in d if c.startswith('x_')]].to_numpy();F=np.c_[F,[np.log1p(len(g[0])) for g in gs]];C=np.stack([composition(g) for g in gs]);T=np.stack([change(g,p) for g,p in zip(gs,ps)]);E=np.stack([edges(g) for g in gs]);D=E-np.stack([edges(g) for g in ps]);features={'B0 rank factor':F,'B1 composition':np.c_[F,C],'B2 turnover':np.c_[F,C,T],'B3 soft-edge':np.c_[F,C,T,E,D]};base=np.full(len(d),np.nan); all_dates=np.unique(dates)
  for dt in all_dates:
   # Strict inequality avoids assumptions about same-day return availability.
   avail=np.flatnonzero(ends<dt);past=np.unique(dates[avail]);te=np.flatnonzero(dates==dt)
   if len(past)<8:continue
   tr=avail[dates[avail]<past[-3]];va=avail[dates[avail]>=past[-3]]
   # Validation is after training; purge training labels that overlap its first formation.
   tr=tr[ends[tr]<past[-3]]
   if len(tr)==0:continue
   base[te],alpha=ridge_select(F,target,tr,va,te,dates)
   yr=pd.Timestamp(dt).year
   if yr<a.start_year or yr>a.end_year:continue
   def save(name,p,seed=-1,param=np.nan):
    q=d.iloc[te][['firm_id','ticker','date','label_end','horizon','y']].copy();q['rank_target']=target[te];q['pred']=p;q['model']=name;q['seed']=seed;outputs.append(q);params.append({'horizon':h,'date':dt,'model':name,'seed':seed,'alpha_or_weight':param,'train_n':len(tr),'validation_n':len(va)})
   save('B0 rank factor',base[te],param=alpha);p,al=ridge_select(F,y,tr,va,te,dates);save('B-1 raw factor',p,param=al)
   for name,X in list(features.items())[1:]:
    p,al=ridge_select(X,target,tr,va,te,dates,base_dim=F.shape[1]);save(name,p,param=al)
   # All residual labels are generated by earlier expanding-window baseline fits.
   res=target-base;known=avail[np.isfinite(res[avail])];rd=np.unique(dates[known])
   if len(rd)>=5:
    rv=known[dates[known]>=rd[-2]];rt=known[(dates[known]<rd[-2])&(ends[known]<rd[-2])]
    if len(rt):
     # Linear residual comparator and identical neural head with / without soft edges.
     O=np.c_[C,T];sc=StandardScaler().fit(O[rt]);Z=sc.transform(O).clip(-8,8);fit=Ridge(alpha=1000).fit(Z[rt],res[rt]);v=fit.predict(Z[rv]);w=max([0,.25,.5,1.],key=lambda w:cross_ic(target[rv],base[rv]+w*v,dates[rv]));save('R0 residual ridge',base[te]+w*fit.predict(Z[te]),param=w)
     if not a.ridge_only:
      for seed in a.seeds:
       for kind,name in [('mlp','R1 residual MLP'),('noedge','R2 temporal no-edge'),('soft','R3 temporal soft GNN')]:
        p,w=neural(O,res,base,target,rt,rv,te,dates,gs,ps,kind,seed,a.epochs);save(name,p,seed,w)
   print(h,yr,'n=',len(te),'rank IC=',round(cross_ic(target[te],base[te],dates[te]),4),flush=True)
 if not outputs:raise ValueError('No evaluation periods')
 pred=pd.concat(outputs,ignore_index=True);pred.to_csv(out/'predictions_by_seed.csv.gz',index=False,compression='gzip');pd.DataFrame(params).to_csv(out/'fit_parameters.csv',index=False)
 # Average scores across seeds before evaluation, never count seeds as independent market years.
 cols=['horizon','date','label_end','firm_id','ticker','model','y','rank_target'];pred=pred.groupby(cols,as_index=False).pred.mean();pred.to_csv(out/'predictions.csv.gz',index=False,compression='gzip');metrics=[]
 for (h,dt,name),g in pred.groupby(['horizon','date','model']):
  g=g.sort_values(['pred','firm_id']);k=len(g)//5;lo=g.y.iloc[:k];hi=g.y.iloc[-k:];w=g.y.clip(g.y.quantile(.01),g.y.quantile(.99));metrics.append(dict(horizon=h,date=dt,model=name,n=len(g),ic=spearmanr(g.pred,g.y).statistic,spread=hi.mean()-lo.mean(),winsor_spread=w.iloc[-k:].mean()-w.iloc[:k].mean()))
 met=pd.DataFrame(metrics);met.to_csv(out/'date_metrics.csv',index=False);b=met[met.model.eq('B0 rank factor')][['horizon','date','ic','spread']].rename(columns={'ic':'base_ic','spread':'base_spread'});met=met.merge(b,on=['horizon','date']);met['delta_ic']=met.ic-met.base_ic;met['delta_spread']=met.spread-met.base_spread
 rows=[]
 for (h,name),g in met.groupby(['horizon','model']):
  z=g.delta_ic.dropna();se=z.std(ddof=1)/np.sqrt(len(z));stat=z.mean()/se if se>0 else np.nan;crit=student_t.ppf(.975,len(z)-1) if len(z)>1 else np.nan;rows.append(dict(horizon=h,model=name,dates=len(z),ic=g.ic.mean(),spread=g.spread.mean(),winsor_spread=g.winsor_spread.mean(),delta_ic=z.mean(),delta_spread=g.delta_spread.mean(),t=stat,p=2*student_t.sf(abs(stat),len(z)-1),ci_low=z.mean()-crit*se,ci_high=z.mean()+crit*se))
 summary=pd.DataFrame(rows);summary.to_csv(out/'summary.csv',index=False);print(summary.round(4).to_string(index=False));(out/'config.json').write_text(json.dumps(vars(a),indent=2))
 pairs=[]
 for h,g in met.groupby('horizon'):
  for model,ref in [('B1 composition','B0 rank factor'),('B2 turnover','B1 composition'),('B3 soft-edge','B2 turnover'),('R3 temporal soft GNN','R2 temporal no-edge'),('B1 composition','B-1 raw factor')]:
   x=g[g.model.eq(model)].set_index('date').ic;y=g[g.model.eq(ref)].set_index('date').ic;z=(x-y).dropna()
   if len(z)<2:continue
   se=z.std(ddof=1)/np.sqrt(len(z));tstat=z.mean()/se if se>0 else np.nan;crit=student_t.ppf(.975,len(z)-1);pairs.append(dict(horizon=h,model=model,reference=ref,dates=len(z),delta_ic=z.mean(),t=tstat,p=2*student_t.sf(abs(tstat),len(z)-1),ci_low=z.mean()-crit*se,ci_high=z.mean()+crit*se))
 pd.DataFrame(pairs).to_csv(out/'pairwise.csv',index=False)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',default='v3_data');p.add_argument('--out',default='v3_results');p.add_argument('--horizons',nargs='+',type=int,default=[6,12]);p.add_argument('--start-year',type=int,default=2010);p.add_argument('--end-year',type=int,default=2025);p.add_argument('--epochs',type=int,default=10);p.add_argument('--seeds',nargs='+',type=int,default=[11,22,33]);p.add_argument('--ridge-only',action='store_true');run(p.parse_args())
