import numpy as np, pandas as pd, torch
from chronos import BaseChronosPipeline

df = pd.read_csv("data/BTCUSDT_5m.csv", index_col=0, parse_dates=True)
close = df["close"].values.astype(np.float32)
n = len(close)
CTX, H = 512, 12
test_start = int(n * 0.8)

device = "mps" if torch.backends.mps.is_available() else "cpu"
pipe = BaseChronosPipeline.from_pretrained(
    "amazon/chronos-bolt-small", device_map=device, torch_dtype=torch.float32
)

preds, last, actual = [], [], []
for t in range(test_start, n - H, H):
    ctx = torch.tensor(close[t - CTX:t])  # only past data is visible to the model
    q, _ = pipe.predict_quantiles(
        context=ctx, prediction_length=H, quantile_levels=[0.1, 0.5, 0.9]
    )
    preds.append(q[0, -1, 1].item())  # median forecast at the end of the hour
    last.append(close[t - 1])
    actual.append(close[t + H - 1])

preds, last, actual = map(np.array, (preds, last, actual))
print(f"model MAE:       {np.mean(np.abs(preds - actual)):.2f}")
print(f"flat MAE:        {np.mean(np.abs(last - actual)):.2f}")
print(f"model direction: {np.mean(np.sign(preds - last) == np.sign(actual - last)):.3f}")
print(f"always-up:       {np.mean(actual > last):.3f}")
