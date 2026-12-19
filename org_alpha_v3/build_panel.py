"""Construct point-in-time-proxy panel from original Excel and Yahoo monthly.csv."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
PATTERNS={
'finance':r'\bcfo\b|financ|treasur|controller|accounting|\btax\b|audit',
'operations':r'\bcoo\b|operat|manufactur|production|plant|supply chain|logistic|procurement',
 'technology':r'\bcto\b|\bcio\b|technology|information systems|software|engineering|digital|cyber',
 'research':r'research|\br&d\b|scientific|innovation|product development',
 'sales':r'\bsales\b|commercial|business development|revenue|distribution',
 'marketing':r'marketing|\bcmo\b|brand|advertis|customer experience',
 'hr':r'human resources|\bchro\b|personnel|talent|people officer|compensation|labor relations',
 'legal':r'legal|general counsel|attorney|secretary',
 'risk':r'\brisk\b|compliance|regulatory|\bcro\b|ethics',
 'strategy':r'strategy|strategic|corporate development|mergers|acquisitions|planning',
 'communications':r'communications|public relations|public affairs|investor relations|government affairs',
 'international':r'international|global|europe|asia|pacific|latin america|north america|regional',
 'business_unit':r'division|business unit|segment|subsidiary|general manager',
 'sustainability':r'sustainab|environment|\besg\b|health and safety',
 'security':r'physical security|chief security officer',
 'quality':r'quality|continuous improvement',
 'administration':r'administration|administrative|corporate services|shared services',
 'investment':r'investment|portfolio manager|asset management|capital markets',
 'medical':r'medical|clinical|medical affairs',
 'ceo_title':r'\bceo\b|chief executive officer',
 'cfo_title':r'\bcfo\b|chief financial officer',
 'coo_title':r'\bcoo\b|chief operating officer',
 'cto_title':r'\bcto\b|chief technology officer'}
RANKS=['ceo','cxo','president','sevp','evp','svp','vp']; FLAGS=['primary','support','bu','board']; ROLECOLS=list(PATTERNS)+FLAGS+['unclassified']
DEFAULT_BAD={'EP','UCL','POM'}
def build(a):
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 m=pd.read_csv(a.monthly,dtype={'firm_id':str,'ticker':str},parse_dates=['date']);assert not m.duplicated(['firm_id','date']).any()
 bad=DEFAULT_BAD|set(s.upper() for s in a.exclude)
 if a.exclude_file:bad|=set(pd.read_csv(a.exclude_file).ticker.astype(str).str.upper())
 m['ticker']=m.ticker.str.upper();m.loc[m.ticker.isin(bad),['firm_id','ticker']].drop_duplicates().to_csv(out/'excluded_tickers.csv',index=False)
 m=m[~m.ticker.isin(bad)].copy();m['period']=m.date.dt.to_period('M')
 if a.identity_file:
  b=pd.read_csv(a.identity_file,dtype={'firm_id':str,'ticker':str},parse_dates=['valid_from','valid_to']);m=m.merge(b[['firm_id','ticker','valid_from','valid_to']],on=['firm_id','ticker'],how='inner',validate='many_to_one');m=m[m.date.between(m.valid_from,m.valid_to)].drop(columns=['valid_from','valid_to']);age=m.groupby('firm_id').period.transform(lambda s:s.astype('int64')-s.astype('int64').min());m=m[age>=12]
 xcols=[c for c in m if c.startswith('x_')];m.to_csv(out/'monthly_clean.csv.gz',index=False,compression='gzip')
 cache=out/'detailed_nodes.csv.gz'
 if a.reuse_nodes and cache.exists():n=pd.read_csv(cache,dtype={'firm_id':str,'node_id':str},parse_dates=['date'])
 else:
  allflags=RANKS+FLAGS+['dir','sdir','md','smd','se','vc','svc'];d=pd.read_excel(a.workbook,usecols=['year','GV_KEY','uniqueid','role']+allflags,engine='openpyxl');d=d.dropna(subset=['GV_KEY','year','uniqueid']).copy();d['firm_id']=d.GV_KEY.astype('int64').astype(str);d['node_id']=d.uniqueid.astype('int64').astype(str);d=d[d.firm_id.isin(m.firm_id)].copy();d[allflags]=d[allflags].apply(pd.to_numeric,errors='coerce').fillna(0).eq(1).astype('int8');d=d[~(d.board.eq(1)&d[[c for c in allflags if c!='board']].eq(0).all(axis=1))].copy()
  d['date']=pd.to_datetime(d.year.astype(int).astype(str)+'-12-31')+pd.offsets.MonthEnd(a.lag_months);d['level']=np.nan
  for j,k in reversed(list(enumerate(RANKS))):d.loc[d[k].eq(1),'level']=j
  titles=d.role.fillna('').str.lower()
  for k,p in PATTERNS.items():d[k]=titles.str.contains(p,regex=True).astype('int8')
  n=d.groupby(['firm_id','date','node_id'],as_index=False).agg({**{k:'max' for k in list(PATTERNS)+FLAGS},'level':'min'});n['unclassified']=n[list(PATTERNS)].sum(axis=1).eq(0).astype('int8');n.to_csv(cache,index=False,compression='gzip')
 n=n[n.firm_id.isin(m.firm_id)].copy();keys=n[['firm_id','date']].drop_duplicates().sort_values(['firm_id','date']);keys['prior_date']=keys.groupby('firm_id').date.shift();keys=keys[(keys.date.dt.year-keys.prior_date.dt.year)==1].copy();panels=[]
 for firm,g in m.groupby('firm_id'):
  g=g.sort_values('date').set_index('period');g=g.reindex(pd.period_range(g.index.min(),g.index.max(),freq='M'));r=g.ret.to_numpy(dtype=float, copy=True);r[(r < -1)|~np.isfinite(r)]=np.nan
  for h in a.horizons:
   y=pd.Series(1+r,index=g.index).rolling(h,min_periods=h).apply(np.prod,raw=True).shift(-h)-1;z=g[xcols].copy();z['y']=y;z['firm_id']=firm;z['ticker']=g.ticker;z['date']=g.index.to_timestamp(how='end').normalize();z['label_end']=z.date+pd.offsets.MonthEnd(h);z['horizon']=h;panels.append(z.reset_index(drop=True))
 panel=pd.concat(panels,ignore_index=True).merge(keys,on=['firm_id','date'],how='inner',validate='many_to_one');panel=panel[np.isfinite(panel.y)&np.isfinite(panel[xcols]).all(axis=1)].sort_values(['horizon','date','firm_id']);panel.to_csv(out/'panel.csv',index=False);panel.groupby(['horizon','date']).size().rename('n').to_csv(out/'coverage.csv');print('Detailed nodes:',len(n),'role flags:',len(ROLECOLS),'excluded symbols:',sorted(bad),flush=True);print(panel.groupby('horizon').agg(rows=('y','size'),firms=('firm_id','nunique'),dates=('date','nunique')),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workbook',default='data/20260721_OD_Database_1993_2024b.xlsx');p.add_argument('--monthly',default='data/monthly.csv');p.add_argument('--out',default='v3_data');p.add_argument('--lag-months',type=int,default=6);p.add_argument('--horizons',nargs='+',type=int,default=[6,12]);p.add_argument('--exclude',nargs='*',default=[]);p.add_argument('--exclude-file');p.add_argument('--identity-file');p.add_argument('--reuse-nodes',action='store_true');build(p.parse_args())
