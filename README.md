# Organizational alpha lab v2

**Synthetic results, not historical evidence of alpha.** The free public workbook could not be fetched from the execution environment (DNS failure). The model suite is implemented in PyTorch and scikit-learn; no PyG dependency. The data acquisition / schema normalization remains your responsibility. The real-input route uses the same evaluation engine.

## Quick start

```bash
python -m pip install -r requirements.txt
python run.py --out reproduced
```

Default: 3 seeds (11,22,33), 3 scenarios (null, linear, temporal), 2 horizons (6,12), 10 models, 12 maximum epochs. 90 firms x 24 years; first year used only as history, leaving 2070 graph/target observations per scenario/horizon/seed. Initial size 12–35, hires/departures and rewiring; tree depth fixed at two edges. Five persistent factors and log graph size for all models. Same noise/graphs/factors across scenarios and horizons within each seed. The planted signal is 0.04 times a standardized direct-edge statistic or nonlinear shared-manager/change statistic in annual expected-return parameter; half-year expected parameter is half that. Independent 13% half-year noise, compounded at 12 months; synthetic returns floored at -95% per half-year. Not calibrated to actual stocks.

E0 factors + graph size; E1 role proportions; E2 normalized direct role-to-role edge counts (edge share and per-role manager counts); E3 adds 2/3-hop paths and distinct shared-manager/subordinate pairs; E4 adds prior-to-current changes; E5 MLP on E4 inputs; E6 directed 2-layer message passing with masked mean/max/root and role-specific pooling; E7 shared-weight encoder on current and prior graphs, concatenating embeddings and difference; P0 factor MLP; P1 same temporal GNN with parent assignments permuted within depth, preserving each manager's span and role counts. This placebo does not necessarily destroy all organizational signal (composition, span, depth remain); independently permuted changed snapshots may distort edge persistence. Graphs have one parent per node, allow forests; matrix reporting not supported. Dense padded batches are intended for top management, not thousands of employees.

Split uses sorted unique formation dates: ~60% training, ~18% validation, rest testing. Labels ending on/after next split's start purged. Scaling and missing-factor imputation fit only on train; ridge alpha selected from 1,10,100,1000,10000 and neural early stopping on validation MSE; no refitting on validation. Test IC is mean per-formation-date Spearman correlation; spread is mean top-minus-bottom quintile forward total return, not annualized, not adjusted for costs or factor exposures. R2 vs factor = 1 - MSE(model)/MSE(E0); R2 vs mean uses training target mean. Test dates only six in each simulation, seeds not independent market histories; no significance claims. Fixed hyperparameters and no cost modeling. Same firms can appear in train and test by design; no held-out-firm generalization test. Outputs: results.csv (one row per model), summary.csv (seed mean and SD), date_metrics.csv, predictions.csv.gz (individual predictions).

## Real data

1. Download Albert, Eklund & Tang's [Public Org-Structure Database](https://organizationdesign.github.io/homepage/data/), [Excel release](https://github.com/OrganizationDesign/homepage/releases/download/v20260721/20260721_OD_Database_1993_2024b.xlsx). Cite their SMJ article DOI 10.1002/smj.70029; CC BY-NC 4.0. This is executive roles/hierarchy, **not observed reporting edges**. Inspect workbook sheets/columns and map the role/rank fields using its codebook. Do not invent manager identities. For verified manager-report histories use [The Org historical snapshots](https://developers.theorg.com/flat-files) (request coverage/pricing) or another licensed source. Confirm point-in-time capture, historical backfills vs retrospective reconstructions, universe inclusion, publication dates. For public data use `composition` or `hierarchy-proxy` only, never label proxy edges as actual reporting lines.
2. Download [CRSP monthly CIZ returns](https://wrds-www.wharton.upenn.edu/pages/about/data-vendors/center-for-research-in-security-prices-crsp/) via university WRDS access. Export security ID PERMNO, month, total return MthRet, terminal/delisting indicator, lagged point-in-time firm characteristics. CIZ returns already incorporate delisting returns; do not double count. Link GVKEY to PERMNO using valid date ranges from CRSP/Compustat linking table, choose primary common share class at formation. Preserve former firms and historical membership; avoid ticker-only joins. [Open Source Asset Pricing](https://www.openassetpricing.com/) supplies characteristics (not a substitute for stock-level returns); merge by PERMNO and YYYYMM with published availability. Use size, value, momentum, profitability, investment, leverage, volatility, industry; one-hot encode industry into x_ columns using a pre-specified taxonomy. Verify publication lags. If lack WRDS, a free price provider is only an exploratory substitute, prone to survivorship/delisting bias. No live API or authentication embedded.
3. Normalize the source exports to the two input CSVs. The included script prepares forward returns, not the provider-specific mapping (workbook not accessible here). Example CSVs supplied in `example/`.

`snapshots.csv` one complete graph per firm and date, fields:
- firm_id: stable security/firm mapping, identical to monthly file; node_id unique within snapshot; role: standardized category, preferably <=30; available_date: date all information in graph was public; parent_id: observed manager node_id or empty if root/unknown. For proxy mode supply level (integer, lower = more senior). For public workbook roles can be built from standardized role flags and level from hierarchy; select a consistent role taxonomy rather than raw title. If available_date is unknown, obtain original filing date from SEC; a conservative lag sensitivity is not proof of point-in-time availability. Do not use current snapshots backdated. Supply one complete snapshot per firm/month.

`monthly.csv` fields: firm_id,date (month end),ret (monthly total return decimal),terminal (1 for final delisting event, 0 otherwise), x_size,x_value,x_momentum,... (all x_ columns available at formation). CRSP data must be correctly mapped to this schema; returns after a terminal event assumed held in zero-return cash; otherwise missing months cause exclusion, report exclusions and audit whether systematic. If terminal is absent the adapter defaults to 0 and cannot distinguish delisting from missing data. No security-switch/reinvestment modeling. Use one selected security per firm, audit changes. Monthly data should extend beyond last formation by the target horizon.

```bash
python prepare.py --snapshots snapshots.csv --monthly monthly.csv --edge-mode observed --horizon 6 --out real6
python run.py --nodes real6/nodes.csv --panel real6/panel.csv --horizons 6 --out backtest6
python prepare.py --snapshots snapshots.csv --monthly monthly.csv --edge-mode observed --horizon 12 --out real12
python run.py --nodes real12/nodes.csv --panel real12/panel.csv --horizons 12 --out backtest12
```

For public hierarchy use `--edge-mode hierarchy-proxy` (only link to a unique candidate at nearest more senior level; ambiguous nodes remain roots), or `--edge-mode composition` (no edges; E0/E1 primarily meaningful). Proxy can be confounded by titles, coverage and role counts; not actual edge alpha. In normalized nodes CSV date is month-end formation date; panel date matches exactly. The runner uses prior available graph, not necessarily prior calendar year; audit stale gaps. It drops first snapshot and unmatched/nonfinite targets, uses role vocabulary from early dates only (unseen roles -> other), and takes a common matched sample for all models. For highly irregular filing dates use synchronized annual/quarterly formation dates with a point-in-time as-of join before running; otherwise tiny monthly cross-sections and selection bias. One observation per firm/date. `--horizons` labels the already-computed real target, not a recalculation; run separately for each horizon.

## Before claiming alpha

Freeze a final holdout and use rolling or expanding validation on earlier periods. Include industry/size controls, coverage proxies and graph density; compare prediction loss against matched factor baseline and paired IC by date; use HAC or block bootstrap for overlapping horizons, calendar-time factor-adjusted monthly long-short portfolio returns with staggered vintages, transaction costs/borrow, turnover, delisting and multiple-testing controls. Consider held-out industries/firms and compare against simple engineered motif/interaction regressions. Check label timestamps, filing publication, source selection/survivorship, data rights. The supplied pipeline computes ranking and gross forward spreads only; not yet a trading simulator, statistical inference or risk-adjusted alpha estimator. Real source schema and actual market results not verified.

## Diagnostic and smoke test

`python oracle.py` adds a diagnostic in which the exact planted structural statistic is supplied as one additional ridge feature (known only because we defined the simulator). It is NOT a fair model comparison or usable real-world predictor. `results/oracle.csv` records this diagnostic. This shows some recoverable signal despite weak neural performance. Read scenario labels in CSV with `pd.read_csv(..., keep_default_na=False)` because pandas can interpret the literal scenario name `null` as missing.

The example files are synthetic fixtures with randomly generated monthly returns; they are not the same return generator used in the primary simulations and are not evidence of alpha. The observed-edge adapter and runner were smoke-tested end-to-end on them with one seed and two epochs:

```bash
python prepare.py --snapshots example/snapshots.csv --monthly example/monthly.csv --edge-mode observed --horizon 12 --out smoke
python run.py --nodes smoke/nodes.csv --panel smoke/panel.csv --horizons 12 --seeds 11 --epochs 2 --out smoke/results
```

Output: 276 labeled snapshots, 5926 graph nodes, zero exclusions at preparation, all ten models ran. The external data workflow still requires provider-specific normalization and has not been tested on the actual source files. The richest linear feature vector is 791 columns including financial factors, size, static and change features (many are constant/collinear in this two-level simulated tree).
