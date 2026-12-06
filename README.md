# ChartPrediction

Walk-forward evaluation of time-series models (Chronos-Bolt, Kronos) on Delta Exchange BTC futures candles, compared against naive baselines.

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python fetch_delta.py    # download 5m candles to data/
python baseline.py       # naive benchmarks on the held-out last 20%
python eval_chronos.py   # Chronos-Bolt zero-shot test on the same period
```

## Notes

- Data and model folders are excluded from git (see `.gitignore`).
- The test period is never used for tuning. Compare every model against `baseline.py` on the same split.
