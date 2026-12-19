# Organizational Alpha Lab v3

Add-on to v2; do not overwrite your existing results. Requires the original Albert, Eklund & Tang workbook and `data/monthly.csv` produced by `download_market_data.py`. No new Yahoo downloads required. Research use only; the workbook is not redistributed here.

## Run from your existing org_alpha_v2 folder (Git Bash, Windows)

Extract the archive and place the Python files from `org_alpha_v3/` in your project root alongside `run.py` and `prepare.py`. Alternatively keep the folder and prefix script paths with `org_alpha_v3/` (all paths are relative to current working directory). The following assumes the latter.

```bash
python -m pip install -r org_alpha_v3/requirements.txt
python org_alpha_v3/build_panel.py
python org_alpha_v3/run_v3.py --ridge-only --out v3_ridge
python org_alpha_v3/run_v3.py --seeds 11 22 33 --epochs 10 --out v3_results
python org_alpha_v3/factor_alpha.py --ff5 data/F-F_Research_Data_5_Factors_2x3_CSV.zip --momentum data/F-F_Momentum_Factor_CSV.zip
```

Quick test of neural models (two formation dates, single seed):

```bash
python org_alpha_v3/run_v3.py --start-year 2024 --end-year 2025 --seeds 11 --epochs 3 --out v3_quick
```

The full run expands training every June from 2010 through 2025 and evaluates both 6- and 12-month outcomes. Older observations are used for estimation and cross-fitted residuals; training and validation labels must be fully realized **strictly before** the next evaluation date, and training labels must end strictly before the first validation formation. Each annual financial baseline is refit on all eligible historical observations after selecting alpha using the last three eligible years. Residual learners use only previously generated OOS financial baseline errors, with the last two eligible residual years for model/weight selection and purging of training residual labels. The residual learners do not refit after early stopping. No model is selected on the current year's outcomes.

## Models

- B-1 raw factor: ridge trained on raw forward return, alpha chosen by validation rank IC.
- B0 rank factor: identical controls, but target is within-formation percentile return rank minus 0.5. Includes management team size for continuity with v2.
- B1 composition: fixed dictionary of 23 title flags, four original function/board flags, and unclassified flag (28 overlapping indicators; not mutually exclusive). Eight seniority states including missing. Cross-products with seniority, depth and known-level share.
- B2 turnover: B1 plus changes in roles and proportions, entries/exits, executive team growth, inferred promotion/demotion counts, CEO-set change. Entries/exits are measured only between consecutive annual observations, not verified hires/firings.
- B3 soft-edge: B2 plus normalized 28x28 role-to-role projected expected edge mass and changes. Each executive with known seniority is connected to all executives at the nearest observed higher seniority, with uniform weights summing to one per subordinate. Not a calibrated probability model or observed reporting relationship. Unknown hierarchy stays disconnected. Multi-label projection entries can overlap, so normalization by edge mass is not a probability distribution across role pairs.
- R0 residual ridge: regress OOS rank errors on composition and turnover.
- R1 residual MLP: nonlinear residual model on composition and turnover.
- R2 temporal no-edge: same architecture/node inputs as R3, with all adjacency matrices zeroed. This is the matched ablation.
- R3 temporal soft GNN: two directed message-passing layers with shared encoder across current/prior snapshots, mean/CEO/max pooling and difference embedding. All residual models add their prediction to B0 with weight selected from {0,.25,.5,1} on prior validation dates. A zero weight means fallback to baseline, not model failure per se.

Regularization: ridge alpha grid 10 to 100,000. All inputs standardized on the training subset, then clipped. B1–B3 apply a fixed factor of 3 to feature shrinkage (divide standardized organization columns by 3, equivalent to nine times the coefficient penalty). Neural models use AdamW and early stopping; defaults are research choices, not tuned optimal settings. R0 alpha fixed at 1000. Compare B2 vs B1 for turnover, B3 vs B2 for soft-edge features, R3 vs R2 for message passing, and all vs B0. Do not compare rank score MSE to raw-return MSE.

## Data quality and extensions

`build_panel.py` removes EP, UCL and POM from **all** training and testing periods by default. To remove additional ticker candidates, pass `--exclude TICKER1 TICKER2` or `--exclude-file data/exclusions.csv` (one `ticker` column). A verified security interval allowlist can be supplied with `--identity-file data/verified_identities.csv`, columns `firm_id,ticker,valid_from,valid_to`; only listed identities survive, and the first 12 months of each retained interval are discarded to avoid lookbacks crossing the boundary. This does not establish identity by itself. `--lag-months 6` uses June 30 of the following year as a proxy for availability; try `--lag-months 12 --out v3_data_lag12` as a pre-specified robustness check. `--reuse-nodes` only if workbook, ticker cohort and lag are unchanged. Original files are never overwritten.

Additional historical financial controls can be included as `x_` columns in monthly.csv, supplied using point-in-time identifiers and publication dates. Do not use current Yahoo fundamentals for past observations. OpenAP/SEC financial data crosswalk and self-supervised pretraining are not implemented. Neither are observed-manager edges (not available in workbook), risk-adjusted *target* returns, or a true shuffled-edge null that preserves all marginal features. The no-edge control is the more honest comparison for these deterministic soft proxy graphs.

**Major limitations:** Yahoo historical tickers not fully verified; missing/delisted firms, unknown terminal returns, current surviving sample and complete-forward-return conditioning introduce serious selection bias. Complete-case financial feature filter and annual rank targets are conditional on the retained universe. Predictions and portfolios are therefore retrospective diagnostics, not executable strategies; a tradable backtest must form the universe without future return availability and handle delistings/cash explicitly. Role dictionary is manually designed, multi-label and not validated by human coding. Team IDs and year labels are proxies. Annual data dates are not actual historical publication dates. Previously inspected 2019–2025 results are not pristine holdouts. Earlier rolling periods are retrospective too. Factor-adjusted results use no costs and do not remedy selection bias. No claim of investable alpha is warranted.

## Outputs to share

`v3_data/coverage.csv`, `v3_data/excluded_tickers.csv`, `v3_results/summary.csv`, `v3_results/date_metrics.csv`, `v3_results/predictions.csv.gz`, `v3_results/fit_parameters.csv`, `v3_results/config.json`, and `v3_alpha/factor_alpha.csv` / `monthly_portfolios.csv` if available. `predictions_by_seed.csv.gz` retains neural seed results. Summary averages seeds at score level, then calculates annual IC, top/bottom quintile gross spreads, winsorized spread sensitivity (1/99% within formation), paired delta-IC t-statistics and confidence intervals. Conventional paired t-tests are exploratory, unadjusted for multiple testing and dependence. All returns in decimal units. The summary compares on common dates where the specific model exists; inspect `dates`.

The optional factor script constructs calendar-time return series from monthly stock returns (not the compounded forward spreads): each leg starts equally weighted, constituent weights drift within the holding period, long/short leg notionals are reset monthly to one each. For six-month annual cohorts, intervening months have zero excess return. It regresses the long-short excess return on FF5 plus momentum, using HAC(6) standard errors, annual alpha = 12 times monthly intercept. Not net of fees or borrow costs. Factor archive paths must match your downloaded filenames. Factor regression requires at least 24 matched months; verify factor date coverage and units. It does not subtract RF again from zero-net-investment spreads.

`pairwise.csv` provides the incremental IC comparisons between adjacent model specifications and the graph/no-edge ablation. The verification folder contains actual-data regression results and a two-year, one-seed neural smoke test; no proprietary/raw data are included. The FF factor parser/regression was tested with synthetic factor archives, not actual FF returns.
