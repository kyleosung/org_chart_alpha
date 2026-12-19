"""Paired six-factor alpha tests using the existing V3 monthly portfolios."""
import argparse, re, zipfile
import pandas as pd
import statsmodels.api as sm

FACTORS = ['MKT','SMB','HML','RMW','CMA','MOM']
PAIRS = [('B1 composition','B0 rank factor'), ('B1 composition','B-1 raw factor'),
         ('B2 turnover','B1 composition'), ('B2 turnover','B0 rank factor'),
         ('B2 turnover','B-1 raw factor'), ('B3 soft-edge','B2 turnover'),
         ('R3 temporal soft GNN','R2 temporal no-edge'),
         ('R3 temporal soft GNN','B0 rank factor')]

def french(path, names):
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.lower().endswith('.csv'))
        lines = z.read(name).decode('latin1').splitlines()
    rows = []
    for line in lines:
        v = [x.strip() for x in line.split(',')]
        if re.fullmatch(r'\d{6}', v[0]) and len(v) == len(names)+1:
            rows.append([v[0][:4]+'-'+v[0][4:]] + [float(x)/100 for x in v[1:]])
    return pd.DataFrame(rows, columns=['month']+names).replace([-0.9999,-9.99],float('nan'))

def main(a):
    f = french(a.ff5, ['MKT','SMB','HML','RMW','CMA','RF']).merge(french(a.momentum,['MOM']),on='month',validate='one_to_one')
    p = pd.read_csv(a.portfolios)
    rows = []
    for h, g in p.groupby('horizon'):
        wide = g.pivot(index='month',columns='model',values='ls').reset_index()
        for model, ref in PAIRS:
            d = wide[['month',model,ref]].merge(f,on='month',validate='one_to_one').dropna(subset=[model,ref]+FACTORS).sort_values('month')
            if len(d)<24: raise ValueError(f'Insufficient paired months: {h} {model} {ref}')
            if not pd.PeriodIndex(d.month,freq='M').equals(pd.period_range(d.month.iloc[0],d.month.iloc[-1],freq='M')):
                raise ValueError('Nonconsecutive months; inspect factor coverage before HAC inference.')
            y=d[model]-d[ref]
            fit=sm.OLS(y,sm.add_constant(d[FACTORS])).fit(cov_type='HAC',cov_kwds={'maxlags':6})
            ci=fit.conf_int().loc['const']*12
            rows.append(dict(horizon=h,model=model,reference=ref,months=len(d),annual_delta_alpha=12*fit.params['const'],t=fit.tvalues['const'],p=fit.pvalues['const'],ci_low=ci.iloc[0],ci_high=ci.iloc[1]))
    result=pd.DataFrame(rows);result.to_csv(a.out,index=False);print(result.round(5).to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--portfolios',default='v3_alpha/monthly_portfolios.csv')
    p.add_argument('--ff5',default='data/F-F_Research_Data_5_Factors_2x3_CSV.zip')
    p.add_argument('--momentum',default='data/F-F_Momentum_Factor_CSV.zip')
    p.add_argument('--out',default='v3_alpha/paired_alpha.csv')
    main(p.parse_args())
