import numpy as np, pandas as pd

print("Loading data/BTCUSDT_5m.csv...", flush=True)
df = pd.read_csv("data/BTCUSDT_5m.csv", index_col=0, parse_dates=True)
close = df["close"].values
H = 12                      # forecast 12 bars = 1 hour
n = len(close)
test_start = int(n * 0.8)   # last 20% is the held-out test period
print(f"Loaded {n} bars; test period starts at bar {test_start}.", flush=True)

print("Computing baselines on the test period...", flush=True)
last, actual = [], []
for t in range(test_start, n - H, H):
    last.append(close[t - 1])
    actual.append(close[t + H - 1])
last, actual = np.array(last), np.array(actual)

print(f"test forecasts: {len(last)}")
print(f"'always up' direction hit rate: {np.mean(actual > last):.3f}")
print(f"naive (flat) MAE:               {np.mean(np.abs(actual - last)):.2f}")
