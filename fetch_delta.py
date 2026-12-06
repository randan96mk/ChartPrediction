import os, time, requests, pandas as pd

BASE = "https://api.delta.exchange/v2/history/candles"  # verify against Delta docs
SYMBOL, RES = "BTCUSDT", "5m"
STEP = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600}[RES]
DAYS = 180


def fetch(days=DAYS, chunk=1000):
    end = int(time.time())
    start = end - days * 86400
    rows, t = [], start
    while t < end:
        t_end = min(t + chunk * STEP, end)
        r = requests.get(
            BASE,
            params={"symbol": SYMBOL, "resolution": RES, "start": t, "end": t_end},
            timeout=30,
        )
        r.raise_for_status()
        result = r.json().get("result") or []
        rows += result
        t = t_end
        time.sleep(0.3)  # stay polite with rate limits

    if not rows:
        raise SystemExit(f"No candles returned for {SYMBOL} {RES}; check the symbol with /v2/products.")
    df = pd.DataFrame(rows).drop_duplicates("time").sort_values("time")
    df.index = pd.to_datetime(df["time"], unit="s", utc=True)
    df = df[["open", "high", "low", "close", "volume"]].astype(float)

    os.makedirs("data", exist_ok=True)
    out = f"data/{SYMBOL}_{RES}.csv"
    df.to_csv(out)
    print("saved", out, len(df), "bars", df.index.min(), "->", df.index.max())


if __name__ == "__main__":
    fetch()
