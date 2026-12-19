"""Prepare graph and forward-return CSVs from point-in-time normalized exports."""
import argparse
from pathlib import Path
import numpy as np, pandas as pd

def read(path):
    p=Path(path)
    return pd.read_excel(p) if p.suffix.lower()=='.xlsx' else pd.read_stata(p) if p.suffix.lower()=='.dta' else pd.read_csv(p,dtype={'firm_id':str,'node_id':str,'parent_id':str})

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--snapshots',required=True); ap.add_argument('--monthly',required=True); ap.add_argument('--out',required=True); ap.add_argument('--horizon',type=int,choices=[6,12],required=True); ap.add_argument('--edge-mode',choices=['observed','composition','hierarchy-proxy'],required=True); a=ap.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    n=read(a.snapshots); m=read(a.monthly); n['firm_id']=n.firm_id.astype(str); m['firm_id']=m.firm_id.astype(str); n['node_id']=n.node_id.astype(str)
    # 'available_date' must be date all fields were actually known, not fiscal year end.
    n['date']=pd.to_datetime(n.available_date)+pd.offsets.MonthEnd(0); m['date']=pd.to_datetime(m.date)+pd.offsets.MonthEnd(0)
    if n.duplicated(['firm_id','date','node_id']).any(): raise ValueError('Multiple snapshots in month or duplicate node; choose one complete snapshot first')
    if m.duplicated(['firm_id','date']).any(): raise ValueError('Choose one security per firm at each date; duplicate return keys')
    if a.edge_mode=='composition': n['parent_id']=None
    elif a.edge_mode=='hierarchy-proxy':
        # Conservative proxy: nearest more senior level, ONLY if it has a unique candidate.
        # Lower numeric level is more senior. Multiple candidates -> no edge.
        n['parent_id']=None; n['level']=pd.to_numeric(n.level,errors='raise')
        for _,g in n.groupby(['firm_id','date']):
            for j,r in g.iterrows():
                higher=g[g.level<r.level]
                if len(higher):
                    nearest=higher[higher.level==higher.level.max()]
                    if len(nearest)==1: n.at[j,'parent_id']=nearest.node_id.iloc[0]
    elif 'parent_id' not in n: raise ValueError('Observed mode requires actual parent_id')
    cols=[c for c in m if c.startswith('x_')]; assert cols, 'Supply point-in-time financial predictors with x_ prefix'
    m['ret']=pd.to_numeric(m.ret,errors='coerce'); assert not (m.ret.dropna() < -1).any(), 'Returns must be decimals and >= -1'; m['terminal']=pd.to_numeric(m.get('terminal',0),errors='raise')
    by={f:g.set_index('date').sort_index() for f,g in m.groupby('firm_id')}; rows=[]; missing=0
    for (firm,date),g in n.groupby(['firm_id','date']):
        if firm not in by or date not in by[firm].index: missing+=1; continue
        q=by[firm]; initial=q.loc[date]; gross=1.; terminal=False; complete=True
        if initial.terminal==1: missing+=1; continue
        for step in range(1,a.horizon+1):
            dt=date+pd.offsets.MonthEnd(step)
            if terminal: continue # proceeds held in zero-return cash after terminal event
            if dt not in q.index or not np.isfinite(q.loc[dt,'ret']): complete=False; break
            gross*=1+q.loc[dt,'ret']; terminal=(q.loc[dt,'terminal']==1 or gross==0)
        if not complete: missing+=1; continue
        rows.append(dict(firm_id=firm,date=date,label_end=date+pd.offsets.MonthEnd(a.horizon),y=gross-1,**{c:initial[c] for c in cols}))
    n[['firm_id','date','node_id','role','parent_id']].to_csv(out/'nodes.csv',index=False); pd.DataFrame(rows,columns=['firm_id','date','label_end','y']+cols).to_csv(out/'panel.csv',index=False)
    print(f'{a.edge_mode}: {len(rows)} labeled snapshots; {missing} excluded for missing coverage or terminal at formation. Graph rows {len(n)}. Audit missingness/delistings before interpreting.')
    (out/'edge_mode.txt').write_text(a.edge_mode+'\n')
if __name__=='__main__': main()
