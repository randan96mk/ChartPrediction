"""Walk-forward test of one model across several separate time blocks.

Usage (from the repo root):
    python multi_period.py chronos
    python multi_period.py kronos

Kronos needs its code cloned into ./Kronos first (see README).
"""
import sys, time
import numpy as np, pandas as pd, torch

if len(sys.argv) != 2 or sys.argv[1] not in ("chronos", "kronos"):
    raise SystemExit("usage: python multi_period.py chronos|kronos")
MODEL = sys.argv[1]

H, CTX, BLOCKS = 12, 512, 5  # forecast 1 hour; 512-bar context; split history into 5 blocks

print("Loading data/BTCUSDT_5m.csv...", flush=True)
df = pd.read_csv("data/BTCUSDT_5m.csv", index_col=0, parse_dates=True)
close = df["close"].values.astype(np.float32)
ts = df.index.to_series()
n = len(close)

if MODEL == "chronos":
    from chronos import BaseChronosPipeline

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Loading Chronos-Bolt-Small on {device}...", flush=True)
    pipe = BaseChronosPipeline.from_pretrained(
        "amazon/chronos-bolt-small", device_map=device, torch_dtype=torch.float32
    )

    def forecast(t):
        ctx = torch.tensor(close[t - CTX:t])  # only past bars
        q, _ = pipe.predict_quantiles(
            inputs=ctx, prediction_length=H, quantile_levels=[0.1, 0.5, 0.9]
        )
        return q[0, -1, 1].item()

else:  # kronos
    sys.path.insert(0, "Kronos")
    from model import Kronos, KronosTokenizer, KronosPredictor

    print("Loading Kronos-small (first run downloads the model)...", flush=True)
    tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
    model = Kronos.from_pretrained("NeoQuasar/Kronos-small")
    model.eval()      # turn off dropout; Apple's GPU backend doesn't support it in attention
    tokenizer.eval()
    predictor = KronosPredictor(model, tokenizer, max_context=512)
    torch.manual_seed(0)  # sampling is random; fix the seed so runs are repeatable

    def forecast(t):
        x = df.iloc[t - CTX:t][["open", "high", "low", "close", "volume"]]
        pred = predictor.predict(
            df=x,
            x_timestamp=ts.iloc[t - CTX:t],
            y_timestamp=ts.iloc[t:t + H],
            pred_len=H, T=1.0, top_p=0.9, sample_count=1, verbose=False,
        )
        return pred["close"].iloc[-1]

starts = list(range(CTX, n - H, H))
edges = np.linspace(0, len(starts), BLOCKS + 1, dtype=int)
print(f"{MODEL}: {len(starts)} windows split into {BLOCKS} blocks", flush=True)

rows, done, t0 = [], 0, time.time()
for b in range(BLOCKS):
    idx = starts[edges[b]:edges[b + 1]]
    preds, last, actual = [], [], []
    for t in idx:
        preds.append(forecast(t))
        last.append(close[t - 1])
        actual.append(close[t + H - 1])
        done += 1
        if done % 50 == 0 or done == len(starts):
            print(f"  {done}/{len(starts)} windows, {time.time() - t0:.0f}s elapsed", flush=True)

    p, l, a = map(np.array, (preds, last, actual))
    row = {
        "block": b + 1,
        "from": str(ts.iloc[idx[0]])[:10],
        "to": str(ts.iloc[idx[-1] + H - 1])[:10],
        "windows": len(a),
        "model_mae": np.mean(np.abs(p - a)),
        "flat_mae": np.mean(np.abs(l - a)),
        "model_dir": np.mean(np.sign(p - l) == np.sign(a - l)),
        "always_up": np.mean(a > l),
    }
    rows.append(row)
    print(
        f"block {row['block']} ({row['from']} to {row['to']}): "
        f"model MAE {row['model_mae']:.2f} vs flat {row['flat_mae']:.2f} | "
        f"direction {row['model_dir']:.3f} vs always-up {row['always_up']:.3f}",
        flush=True,
    )

res = pd.DataFrame(rows)
res.to_csv(f"results_{MODEL}.csv", index=False)
print(f"\nSummary ({MODEL})", flush=True)
print(f"model MAE below flat MAE in {(res.model_mae < res.flat_mae).sum()} of {len(res)} blocks")
print(f"direction minus always-up, averaged over blocks: {(res.model_dir - res.always_up).mean():+.3f}")
print("Saved results_" + MODEL + ".csv")
