"""Calendar-time long-short returns and optional FF5+momentum regression.
Conditional on complete future return paths in panel; NOT an executable backtest.
"""
import argparse, io, re, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

def french(path,names):
 with zipfile.ZipFile(path) as z: txt=z.read(z.namelist()[0]).decode('latin1')
 rows=[]
 for line in txt.splitlines():
  v=[x.strip() for x in line.split(',')]
  if re.fullmatch(r'\d{6}',v[0]) and len(v)==len(names)+1:
   rows.append([pd.Period(v[0][:4]+'-'+v[0][4:],freq='M')]+[float(x)/100 for x in v[1:]])
 return pd.DataFrame(rows,columns=['month']+names).replace([-0.9999,-9.99],np.nan)

def main(a):
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True);p=pd.read_csv(a.predictions,dtype={'firm_id':str},parse_dates=['date','label_end']);m=pd.read_csv(a.monthly,dtype={'firm_id':str},parse_dates=['date']);m['month']=m.date.dt.to_period('M');lookup=m.set_index(['firm_id','month']).ret;series=[]
 for (h,model),d in p.groupby(['horizon','model']):
  # Annual formation: fixed equal-dollar cohorts at formation; buy-and-hold weights drift within each leg.
  # Long and short stock baskets each normalized to one unit at the start of each month.
  # Difference is a 100% long / 100% short, monthly reset of leg notionals; no borrow costs.
  active={}
  for date,g in d.groupby('date'):
   g=g.sort_values(['pred','firm_id']);k=len(g)//5
   if k<1:continue
   long=g.firm_id.iloc[-k:].tolist();short=g.firm_id.iloc[:k].tolist();wl=np.ones(k)/k;ws=np.ones(k)/k
   for step in range(1,h+1):
    month=date.to_period('M')+step
    rl=lookup.reindex(pd.MultiIndex.from_product([long,[month]],names=['firm_id','month'])).to_numpy();rs=lookup.reindex(pd.MultiIndex.from_product([short,[month]],names=['firm_id','month'])).to_numpy()
    if not np.isfinite(rl).all() or not np.isfinite(rs).all():raise ValueError(f'Missing realized path {h} {model} {month}')
    L=wl@rl;S=ws@rs
    if month in active:raise ValueError('Overlapping cohorts: this implementation expects annual formation')
    active[month]=(L-S,L,S,1)
    wl=wl*(1+rl)/(1+L);ws=ws*(1+rs)/(1+S)
  if not active:continue
  for mo in pd.period_range(min(active),max(active),freq='M'):
   r,L,S,on=active.get(mo,(0.,0.,0.,0));series.append(dict(horizon=h,model=model,month=mo,ls=r,long=L,short=S,active=on))
 ret=pd.DataFrame(series);ret.to_csv(out/'monthly_portfolios.csv',index=False)
 if not a.ff5 or not a.momentum:return
 factors=french(a.ff5,['MKT','SMB','HML','RMW','CMA','RF']).merge(french(a.momentum,['MOM']),on='month');cols=['MKT','SMB','HML','RMW','CMA','MOM'];rows=[]
 for (h,model),g in ret.groupby(['horizon','model']):
  z=g.merge(factors,on='month').dropna(subset=cols+['ls']);
  if len(z)<24:continue
  f=sm.OLS(z.ls,sm.add_constant(z[cols])).fit(cov_type='HAC',cov_kwds={'maxlags':6});rows.append(dict(horizon=h,model=model,months=len(z),active_months=z.active.sum(),annual_alpha=12*f.params['const'],alpha_t=f.tvalues['const'],alpha_p=f.pvalues['const'],r2=f.rsquared,**{k:f.params[k] for k in cols}))
 pd.DataFrame(rows).to_csv(out/'factor_alpha.csv',index=False);print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--predictions',default='v3_results/predictions.csv.gz');p.add_argument('--monthly',default='v3_data/monthly_clean.csv.gz');p.add_argument('--ff5');p.add_argument('--momentum');p.add_argument('--out',default='v3_alpha');main(p.parse_args())
