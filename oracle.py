"""Diagnostic only: provide exact planted structural score as a feature."""
from run import simulate,scale
import numpy as np,pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

def stat(g):
    r,p=g
    return 4*(np.mean((r[5:]==5)&(p[5:]==1))-np.mean((r[5:]==6)&(p[5:]==2)))
rows=[]
for seed in [11,22,33]:
    for scenario in ['linear','temporal']:
        for h in [6,12]:
            df,X,gs,ps,k=simulate(seed,scenario,h); s=[]
            for g,p in zip(gs,ps):
                r,pa=g; d=stat(g)-stat(p); motif=np.mean([np.any((pa==j)&(r==5)) and np.any((pa==j)&(r==6)) for j in range(1,5)])
                s.append(stat(g) if scenario=='linear' else (motif-.5)*(1+4*d)+2*d*abs(d))
            dates=np.sort(df.date.unique()); a=dates[int(.6*len(dates))]; b=dates[int(.78*len(dates))]; tr=np.flatnonzero((df.date<a)&(df.label_end<a)); va=np.flatnonzero((df.date>=a)&(df.date<b)&(df.label_end<b)); te=np.flatnonzero(df.date>=b); y=df.y.to_numpy(); base=np.c_[X,[np.log1p(len(r)) for r,p in gs]]
            for name,F in [('factor',base),('known_formula',np.c_[base,s])]:
                Z=scale(F,tr); fits=[Ridge(alpha=i).fit(Z[tr],y[tr]) for i in [1,10,100,1000,10000]]; fit=min(fits,key=lambda f:np.mean((y[va]-f.predict(Z[va]))**2)); p=fit.predict(Z[te]); ic=np.mean([spearmanr(y[te][df.date.iloc[te]==date],p[df.date.iloc[te]==date]).statistic for date in dates if date>=b]); mse=np.mean((y[te]-p)**2)
                if name=='factor': m0=mse
                rows.append(dict(seed=seed,scenario=scenario,horizon=h,model=name,ic=ic,r2_vs_factor=1-mse/m0))
r=pd.DataFrame(rows); r.to_csv('results/oracle.csv',index=False); print(r.groupby(['scenario','horizon','model'])[['ic','r2_vs_factor']].mean().round(4))
