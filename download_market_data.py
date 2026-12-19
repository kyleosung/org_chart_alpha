"""Exploratory org_alpha_v2 data adapter. Run from project root.
Workbook: Albert, Eklund & Tang, SMJ doi:10.1002/smj.70029 (CC BY-NC 4.0).
Yahoo ticker matches are candidates, not verified security links. No delisting data.
"""
import argparse, re, time
from pathlib import Path
import numpy as np
import pandas as pd

RANKS = ['ceo','cxo','president','sevp','evp','svp','vp']
FLAGS = RANKS + ['primary','support','bu','board','dir','sdir','md','smd','se','vc','svc']
COLS = ['year','GV_KEY','ticker','company','uniqueid','GICSectors'] + FLAGS

def ticker(s):
    if pd.isna(s): return None
    s=str(s).strip().upper().replace('.', '-')
    return s if re.fullmatch(r'[A-Z][A-Z0-9-]{0,12}', s) else None

def flag(r,k): return r[k] == 1

def classify(r):
    if flag(r,'ceo'): return 'CEO'
    f=[k for k in ['primary','support','bu'] if flag(r,k)]
    return f[0] if len(f)==1 else 'mixed' if f else 'other'

def load_org(path, data, lag):
    d=pd.read_excel(path,usecols=COLS,engine='openpyxl')
    d=d.dropna(subset=['GV_KEY','year','uniqueid']).copy()
    d['firm_id']=pd.to_numeric(d.GV_KEY,errors='raise').astype('int64').astype(str)
    d['year']=d.year.astype(int)
    d['symbol']=d.ticker.map(ticker)
    d[FLAGS]=d[FLAGS].apply(pd.to_numeric,errors='coerce').fillna(0)
    # Strict exploratory cohort: a single nonmissing symbol per firm over workbook history,
    # and no symbol shared by multiple GVKEYs. Does not prove Yahoo identity.
    valid=d.dropna(subset=['symbol'])[['firm_id','symbol']].drop_duplicates()
    fcounts=valid.groupby('firm_id').symbol.nunique(); scounts=valid.groupby('symbol').firm_id.nunique()
    valid=valid[valid.firm_id.map(fcounts).eq(1)&valid.symbol.map(scounts).eq(1)].copy()
    audit=d[['firm_id','company','ticker','symbol']].drop_duplicates()
    audit['eligible']=audit.firm_id.isin(valid.firm_id)&audit.symbol.isin(valid.symbol)
    audit.to_csv(data/'ticker_audit.csv',index=False)
    mapping=valid.merge(d[['firm_id','company']].drop_duplicates('firm_id'),on='firm_id')
    mapping.to_csv(data/'ticker_candidates.csv',index=False)
    d=d[d.firm_id.isin(mapping.firm_id)].copy()
    # Drop pure board members; preserve ambiguous executive levels as missing.
    d=d[~(d.board.eq(1)&d[[c for c in FLAGS if c!='board']].eq(0).all(axis=1))].copy()
    # A dated proxy: year-end plus configurable months, NOT verified filing dates.
    d['available_date']=pd.to_datetime(d.year.astype(str)+'-12-31')+pd.offsets.MonthEnd(lag)
    d['node_id']=d.uniqueid.astype(str)
    d['role']=d.apply(classify,axis=1)
    d['level']=np.nan
    for rank,k in reversed(list(enumerate(RANKS))): d.loc[d[k].eq(1),'level']=rank
    # Multiple records for one executive can reflect multiple titles. Aggregate deterministically.
    def combine_roles(s):
        u=set(s); return 'CEO' if 'CEO' in u else next(iter(u)) if len(u)==1 else 'mixed'
    nodes=d.groupby(['firm_id','available_date','node_id'],as_index=False).agg(role=('role',combine_roles),level=('level','min'))
    nodes['parent_id']=''
    nodes.to_csv(data/'snapshots.csv',index=False)
    sectors=d.groupby(['firm_id','available_date'],as_index=False).GICSectors.first()
    sectors.to_csv(data/'formation_sectors.csv',index=False)
    print(f'{len(mapping)} eligible ticker candidates; {len(nodes)} normalized nodes; {nodes.groupby(["firm_id","available_date"]).ngroups} snapshots',flush=True)
    return mapping,sectors

def extract(raw,sym):
    if isinstance(raw.columns,pd.MultiIndex):
        for lev in range(raw.columns.nlevels):
            if sym in raw.columns.get_level_values(lev): return raw.xs(sym,axis=1,level=lev)
        return pd.DataFrame()
    return raw

def to_monthly(q,end):
    if q.empty or not {'Adj Close','Close','Volume'}.issubset(q.columns): return pd.DataFrame()
    q=q[['Adj Close','Close','Volume']].dropna(subset=['Adj Close','Close']).copy().sort_index()
    if q.empty: return pd.DataFrame()
    q.index=pd.to_datetime(q.index).tz_localize(None)
    q=q[~q.index.duplicated(keep='last')]
    q['dollar_volume']=q.Close*q.Volume
    g=q.groupby(q.index.to_period('M'))
    m=g.agg(adj_close=('Adj Close','last'),price=('Close','last'),dollar_volume=('dollar_volume','mean'),n_days=('Close','size'))
    m=m.reindex(pd.period_range(m.index.min(),m.index.max(),freq='M'))
    # Exclude partial first/last listing months from price-based features and returns.
    m.loc[m.n_days.lt(10),['adj_close','price','dollar_volume']]=np.nan
    m=m.loc[m.index < pd.Period(end,freq='M')]
    m['ret']=m.adj_close.pct_change(fill_method=None)
    m['x_mom12_1']=m.adj_close.shift(1)/m.adj_close.shift(12)-1
    m['x_mom6_1']=m.adj_close.shift(1)/m.adj_close.shift(6)-1
    m['x_reversal1']=m.ret
    m['x_vol12']=m.ret.rolling(12,min_periods=12).std()*np.sqrt(12)
    m['x_log_dollar_volume']=np.log(m.dollar_volume.where(m.dollar_volume>0))
    m['terminal']=0 # unknown, do NOT fabricate delisting events
    m['date']=m.index.to_timestamp(how='end').normalize()
    return m[['date','ret','terminal','x_mom12_1','x_mom6_1','x_reversal1','x_vol12','x_log_dollar_volume','price','n_days']].reset_index(drop=True)

def run(a):
    data=Path(a.data); data.mkdir(parents=True,exist_ok=True)
    cache=data/'yahoo_cache'; cache.mkdir(exist_ok=True)
    mapping,sectors=load_org(Path(a.workbook),data,a.lag_months)
    if a.org_only: return
    import yfinance as yf
    if a.limit: mapping=mapping.head(a.limit)
    end=a.end or pd.Timestamp.today().replace(day=1).strftime('%Y-%m-%d')
    end=pd.Timestamp(end).replace(day=1).strftime('%Y-%m-%d')
    symbols=mapping.symbol.tolist(); parts=[]; coverage=[]
    def cachepath(sym): return cache/f'{sym}_{a.start}_{end}.csv'
    for start in range(0,len(symbols),a.batch):
        batch=symbols[start:start+a.batch]; todo=[s for s in batch if not cachepath(s).exists()]
        if todo:
            try:
                raw=yf.download(todo,start=a.start,end=end,interval='1d',auto_adjust=False,threads=False,progress=False,group_by='ticker')
                for s in todo:
                    q=to_monthly(extract(raw,s),end)
                    if not q.empty and q.ret.notna().any(): q.to_csv(cachepath(s),index=False)
            except Exception as e: print(f'Batch error {todo}: {e}',flush=True)
            time.sleep(a.pause)
        for s in batch:
            firm=mapping.loc[mapping.symbol.eq(s),'firm_id'].iloc[0]
            p=cachepath(s)
            if not p.exists(): coverage.append(dict(firm_id=firm,ticker=s,status='no usable data',months=0)); continue
            q=pd.read_csv(p,parse_dates=['date']); q['firm_id']=firm; q['ticker']=s
            v=q[q.ret.notna()]; coverage.append(dict(firm_id=firm,ticker=s,status='candidate match',months=len(v),first=v.date.min(),last=v.date.max()))
            parts.append(q)
        print(f'Processed {min(start+a.batch,len(symbols))}/{len(symbols)} symbols',flush=True)
    pd.DataFrame(coverage).to_csv(data/'yahoo_coverage.csv',index=False)
    if not parts: raise SystemExit('No usable Yahoo data; check connection and coverage report.')
    panel=pd.concat(parts,ignore_index=True)
    # As-of sector from lagged workbook; no filling from future records.
    panel=pd.merge_asof(panel.sort_values('date'),sectors.sort_values('available_date'),by='firm_id',left_on='date',right_on='available_date',direction='backward')
    for sector in sorted(panel.GICSectors.dropna().unique()):
        panel[f'x_sector_{int(sector)}']=panel.GICSectors.eq(sector).astype(int)
    panel['x_sector_unknown']=panel.GICSectors.isna().astype(int)
    panel=panel.drop(columns=['available_date','GICSectors']).sort_values(['firm_id','date'])
    panel.to_csv(data/'monthly.csv',index=False)
    print(f'Wrote {len(panel)} stock-months for {panel.firm_id.nunique()} candidate firms to {data/"monthly.csv"}',flush=True)
    print('Audit candidate identities and missing returns before using. Not publication-quality.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--data',default='data'); p.add_argument('--workbook',default='data/20260721_OD_Database_1993_2024b.xlsx'); p.add_argument('--start',default='1992-01-01'); p.add_argument('--end'); p.add_argument('--lag-months',type=int,default=6); p.add_argument('--batch',type=int,default=15); p.add_argument('--pause',type=float,default=2); p.add_argument('--limit',type=int,default=0); p.add_argument('--org-only',action='store_true'); a=p.parse_args(); run(a)
