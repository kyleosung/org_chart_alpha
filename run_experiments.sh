python prepare.py --snapshots data/snapshots.csv --monthly data/monthly.csv --edge-mode hierarchy-proxy --horizon 12 --out real12
python run.py --nodes real12/nodes.csv --panel real12/panel.csv --horizons 12 --out backtest12

python prepare.py --snapshots data/snapshots.csv --monthly data/monthly.csv --edge-mode hierarchy-proxy --horizon 6 --out real6
python run.py --nodes real6/nodes.csv --panel real6/panel.csv --horizons 6 --out backtest6