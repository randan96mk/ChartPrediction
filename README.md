# ChartPrediction

Walk-forward evaluation of time-series models (Chronos-Bolt, Kronos) on Delta Exchange BTCUSDT 5-minute candles, compared against a naive flat-price baseline.

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For Kronos, clone its code into the repo (the folder is git-ignored):

```bash
git clone https://github.com/shiyu-coder/Kronos.git
pip install -r Kronos/requirements.txt
```

## Run

```bash
python fetch_delta.py          # download 180 days of 5m candles to data/
python baseline.py             # flat-price benchmark on the last 20%
python eval_chronos.py         # Chronos-Bolt on the last 20%
python multi_period.py chronos # Chronos-Bolt across 5 separate time blocks
python multi_period.py kronos  # Kronos-small across the same 5 blocks
```

Each `multi_period.py` run saves `results_<model>.csv` (git-ignored) with per-block numbers.

## Notes

- Data and model folders are excluded from git (see `.gitignore`).
- Compare every model against the flat baseline on the same windows. Don't tune settings on a period you plan to report.
