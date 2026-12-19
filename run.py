import argparse, copy
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
torch.set_num_threads(1)
NAMES=['E0 factor ridge','E1 composition ridge','E2 direct ridge','E3 multihop ridge','E4 change ridge','E5 relationship MLP','E6 directed GNN','E7 temporal GNN','P0 factor MLP','P1 shuffled temporal']
def simulate(seed,scenario,h):
    rng=np.random.default_rng(seed); rows=[]; gs=[]; ps=[]; fs=[]; sig=[]; eps=[]
    for i in range(90):
        n=rng.integers(12,36); r=np.r_[np.arange(5),rng.integers(1,8,n-5)]; p=np.r_[-1,np.zeros(4,int),rng.integers(1,5,n-5)]; f=rng.normal(size=5); old=None; last=0
        for t in range(24):
            if t:
                if rng.random()<.25 and len(r)<40: r=np.r_[r,rng.integers(1,8)]; p=np.r_[p,rng.integers(1,5)]
                if rng.random()<.25 and len(r)>10: r=r[:-1]; p=p[:-1]
                j=np.arange(5,len(r)); j=j[rng.random(len(j))<.2]; p[j]=rng.integers(1,5,len(j)); f=.65*f+np.sqrt(1-.65**2)*rng.normal(size=5)
            s=4*(np.mean((r[5:]==5)&(p[5:]==1))-np.mean((r[5:]==6)&(p[5:]==2))); d=s-last; motif=np.mean([np.any((p==j)&(r==5)) and np.any((p==j)&(r==6)) for j in range(1,5)]); g=(r.copy(),p.copy())
            if t: rows.append((str(i),pd.Timestamp(2000+t,12,31))); gs.append(g); ps.append(old); fs.append(f.copy()); sig.append([s,(motif-.5)*(1+4*d)+2*d*abs(d)]); eps.append(rng.normal(size=2))
            old=g; last=s
    df=pd.DataFrame(rows,columns=['firm_id','date']); X=np.stack(fs); S=np.stack(sig); tr=df.date.dt.year<2014; S=(S-S[tr].mean(0))/S[tr].std(0); mu=X@np.array([.025,-.02,.018,.015,-.012]);
    if scenario!='null': mu+=.04*S[:,int(scenario=='temporal')]
    e=np.stack(eps); a=np.maximum(-.95,mu/2+.13*e[:,0]); b=np.maximum(-.95,mu/2+.13*e[:,1]); df['y']=a if h==6 else (1+a)*(1+b)-1; df['label_end']=df.date+pd.offsets.MonthEnd(h); return df,X,gs,ps,8

def shuffle(p,rng):
    depth=np.full(len(p),-1); depth[p<0]=0
    for _ in range(len(p)):
        j=np.flatnonzero((p>=0)&(depth<0)); j=j[depth[p[j]]>=0]
        if not len(j): break
        depth[j]=depth[p[j]]+1
    if (depth<0).any(): raise ValueError('Cycle or invalid graph')
    q=p.copy()
    for d in np.unique(depth[depth>0]):
        j=np.flatnonzero(depth==d); q[j]=rng.permutation(p[j])
    return q

def load(nodes,panel):
    nd=pd.read_csv(nodes,dtype=str); df=pd.read_csv(panel,dtype={'firm_id':str}); nd['date']=pd.to_datetime(nd.date); df['date']=pd.to_datetime(df.date); df['label_end']=pd.to_datetime(df.label_end); assert not df.duplicated(['firm_id','date']).any()
    dates=np.sort(df.date.unique()); cutoff=dates[int(.6*len(dates))]; roles=sorted(nd.loc[nd.date<cutoff,'role'].dropna().unique()); codes={r:i for i,r in enumerate(roles)}; k=len(roles)+1; assert k<=80
    current={}; prior={}
    for (firm,date),g in nd.sort_values('date').groupby(['firm_id','date'],sort=False):
        assert not g.node_id.duplicated().any(); ix={v:i for i,v in enumerate(g.node_id)}; p=np.array([-1 if pd.isna(v) else ix[v] for v in g.parent_id]); shuffle(p,np.random.default_rng(1)); z=(np.array([codes.get(r,k-1) for r in g.role]),p); current[firm,date]=(z,prior.get(firm)); prior[firm]=z
    keep=[]; gs=[]; ps=[]
    for i,row in df.iterrows():
        g,p=current.get((row.firm_id,row.date),(None,None))
        if g is not None and p is not None and np.isfinite(row.y) and row.label_end>row.date: keep.append(i); gs.append(g); ps.append(p)
    df=df.loc[keep].reset_index(drop=True); cols=[c for c in df if c.startswith('x_')]; assert cols; return df,df[cols].to_numpy(float),gs,ps,k

def features(g,k):
    r,p=g; n=len(r); H=np.eye(k)[r]; A=np.zeros((n,n)); j=np.flatnonzero(p>=0); A[p[j],j]=1
    def proj(B): M=H.T@B@H; return (M/max(1,M.sum())).ravel()
    C=np.r_[H.mean(0),np.log1p(n)]; M=H.T@A@H; D=np.r_[proj(A),(M/np.maximum(1,H.sum(0))[:,None]).ravel()]; A2=A@A; B=A.T@A; L=A@A.T; np.fill_diagonal(B,0); np.fill_diagonal(L,0); return C,D,np.r_[proj(A2),proj(A2@A),proj(B),proj(L)]
def pack(gs,k):
    n=max(len(r) for r,p in gs); x=np.zeros((len(gs),n,k),np.float32); a=np.zeros((len(gs),n,n),np.float32); m=np.zeros((len(gs),n,1),np.float32)
    for i,(r,p) in enumerate(gs):
        j=np.arange(len(r)); x[i,j,r]=1; m[i,j]=1; j=j[p>=0]; a[i,p[j],j]=1
    return tuple(torch.from_numpy(v) for v in [x,a,m])
class Encoder(nn.Module):
    def __init__(self,k):
        super().__init__(); d=12; self.first=nn.Linear(k,d); self.layers=nn.ModuleList([nn.Linear(3*d,d) for _ in range(2)]); self.dim=d*(3+k)
    def forward(self,x,a,m):
        h=torch.relu(self.first(x))*m
        for layer in self.layers: h=torch.relu(layer(torch.cat([h,a.transpose(1,2)@h,(a@h)/a.sum(2,keepdim=True).clamp_min(1)],-1)))*m
        root=(a.sum(1)==0).unsqueeze(-1)*m; role=(x.transpose(1,2)@h)/x.sum(1).unsqueeze(-1).clamp_min(1); return torch.cat([h.sum(1)/m.sum(1),h.masked_fill(m==0,-1e6).amax(1),(h*root).sum(1)/root.sum(1).clamp_min(1),role.flatten(1)],1)
class Net(nn.Module):
    def __init__(self,d,k,kind):
        super().__init__(); self.kind=kind
        if kind!='mlp': self.enc=Encoder(k); d+=self.enc.dim*(3 if kind=='temporal' else 1)
        self.head=nn.Sequential(nn.Linear(d,32),nn.ReLU(),nn.Dropout(.15),nn.Linear(32,1))
    def forward(self,x,g,p):
        if self.kind!='mlp':
            z=self.enc(*g)
            if self.kind=='temporal': w=self.enc(*p); x=torch.cat([x,z,w,z-w],1)
            else: x=torch.cat([x,z],1)
        return self.head(x).squeeze(1)
def scale(X,tr):
    X=np.array(X,float); X[~np.isfinite(X)]=np.nan; med=np.nan_to_num(np.nanmedian(X[tr],0)); X=np.where(np.isnan(X),med,X); return StandardScaler().fit(X[tr]).transform(X).clip(-8,8).astype('f')
def fit_nn(X,y,tr,va,te,k,kind,G,P,seed,epochs):
    torch.manual_seed(seed); rng=np.random.default_rng(seed); X=torch.tensor(X); y=torch.tensor(y,dtype=torch.float32); mean=y[tr].mean(); sd=y[tr].std().clamp_min(1e-6); y=(y-mean)/sd; net=Net(X.shape[1],k,kind); opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01); best=np.inf; stale=0
    def pred(j): return net(X[j],tuple(v[j] for v in G) if G else None,tuple(v[j] for v in P) if P else None)
    for ep in range(epochs):
        net.train()
        for j in np.array_split(rng.permutation(tr),int(np.ceil(len(tr)/128))):
            opt.zero_grad(); loss=(pred(j)-y[j]).square().mean(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad(): val=float((pred(va)-y[va]).square().mean())
        if val<best-1e-5: best=val; state=copy.deepcopy(net.state_dict()); stale=0
        else: stale+=1
        if stale>=4: break
    net.load_state_dict(state); net.eval()
    with torch.no_grad(): return (torch.cat([pred(j) for j in np.array_split(te,int(np.ceil(len(te)/128)))])*sd+mean).numpy()
def evaluate(df,X,gs,ps,k,seed,epochs):
    dates=np.sort(df.date.unique()); a=dates[int(.6*len(dates))]; b=dates[int(.78*len(dates))]; tr=np.flatnonzero((df.date<a)&(df.label_end<a)); va=np.flatnonzero((df.date>=a)&(df.date<b)&(df.label_end<b)); te=np.flatnonzero(df.date>=b); assert min(map(len,[tr,va,te]))>0
    y=df.y.to_numpy(float); C,D,Q=map(np.stack,zip(*(features(g,k) for g in gs))); Cp,Dp,Qp=map(np.stack,zip(*(features(g,k) for g in ps))); base=np.c_[X,C[:,-1]]; F=[base,np.c_[base,C[:,:-1]],np.c_[base,C[:,:-1],D],np.c_[base,C[:,:-1],D,Q],np.c_[base,C[:,:-1],D,Q,C-Cp,D-Dp,Q-Qp]]
    G=pack(gs,k); P=pack(ps,k); rng=np.random.default_rng(seed+100); cache={}
    def sh(g):
        r,p=g; key=(r.tobytes(),p.tobytes());
        if key not in cache: cache[key]=shuffle(p,rng)
        return r,cache[key]
    SG=pack([sh(g) for g in gs],k); SP=pack([sh(g) for g in ps],k); rows=[]; periods=[]; predictions=[]
    for i,m in enumerate(NAMES):
        if i<5:
            Z=scale(F[i],tr); fits=[Ridge(alpha=a).fit(Z[tr],y[tr]) for a in [1,10,100,1000,10000]]; fit=min(fits,key=lambda f:np.mean((y[va]-f.predict(Z[va]))**2)); pred=fit.predict(Z[te]); alpha=fit.alpha
        else:
            Z=scale(F[4] if i==5 else base,tr); kind='mlp' if i in [5,8] else 'graph' if i==6 else 'temporal'; g,p=(SG,SP) if i==9 else (G,P) if i in [6,7] else (None,None); pred=fit_nn(Z,y,tr,va,te,k,kind,g,p,seed,epochs); alpha=np.nan
        if i==0: baseline=pred.copy()
        tmp=df.iloc[te][['firm_id','date','y']].copy(); tmp['pred']=pred; tmp['model']=m; predictions.append(tmp); ic=[]; ls=[]
        for date, group in tmp.groupby('date'):
            if len(group)<5: continue
            v=spearmanr(group.y,group.pred).statistic; n=len(group)//5; s=group.sort_values(['pred','firm_id']); spread=s.y.iloc[-n:].mean()-s.y.iloc[:n].mean(); ic.append(v); ls.append(spread); periods.append(dict(model=m,date=date,ic=v,spread=spread,n=len(group)))
        mse=np.mean((y[te]-pred)**2); rows.append(dict(model=m,ic=np.nanmean(ic),spread=np.mean(ls),r2_vs_factor=1-mse/np.mean((y[te]-baseline)**2),r2_vs_mean=1-mse/np.mean((y[te]-y[tr].mean())**2),alpha=alpha,n_train=len(tr),n_val=len(va),n_test=len(te),test_dates=len(ic)))
    return pd.DataFrame(rows),pd.DataFrame(periods),pd.concat(predictions)
def main():
    p=argparse.ArgumentParser(); p.add_argument('--nodes'); p.add_argument('--panel'); p.add_argument('--out',default='results'); p.add_argument('--seeds',nargs='+',type=int,default=[11,22,33]); p.add_argument('--scenarios',nargs='+',default=['null','linear','temporal']); p.add_argument('--horizons',nargs='+',type=int,default=[6,12]); p.add_argument('--epochs',type=int,default=12); args=p.parse_args(); out=Path(args.out); out.mkdir(parents=True,exist_ok=True); allr=[]; alld=[]; allp=[]
    configs=[('real',args.horizons[0],s) for s in args.seeds] if args.nodes else [(c,h,s) for c in args.scenarios for h in args.horizons for s in args.seeds]
    for c,h,s in configs:
        data=load(args.nodes,args.panel) if args.nodes else simulate(s,c,h); r,d,pred=evaluate(*data,s,args.epochs)
        for x,L in [(r,allr),(d,alld),(pred,allp)]: x['scenario']=c; x['horizon']=h; x['seed']=s; L.append(x)
        pd.concat(allr).to_csv(out/'results.csv',index=False); pd.concat(alld).to_csv(out/'date_metrics.csv',index=False); print(c,h,s,r.ic.round(3).tolist(),flush=True)
    pd.concat(allp).to_csv(out/'predictions.csv.gz',index=False,compression='gzip'); pd.concat(allr).groupby(['scenario','horizon','model'])[['ic','spread','r2_vs_factor','r2_vs_mean']].agg(['mean','std']).to_csv(out/'summary.csv')
if __name__=='__main__': main()
