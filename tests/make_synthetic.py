"""Creates a SMALL SYNTHETIC file with the same columns as HI-Small_Trans.csv.
Used only to check that the code runs end to end. Results on it mean nothing."""
import numpy as np, pandas as pd
rng = np.random.default_rng(1)
N = 120_000
accs = np.array([f"8{i:07X}" for i in range(4000)])
ts0 = pd.Timestamp("2022-09-01")
rows = []
t = np.sort(rng.integers(0, 14 * 24 * 60, N))
src = rng.choice(accs, N); dst = rng.choice(accs, N)
amt = np.round(np.exp(rng.normal(7, 1.5, N)), 2)
fmt = rng.choice(["Cheque", "Credit Card", "ACH", "Cash", "Wire", "Bitcoin"], N)
cur = rng.choice(["US Dollar", "Euro", "Yen", "Rupee"], N)
lab = np.zeros(N, int)
# planted pattern: rapid forwarding chains with fan-out
for _ in range(60):
    start = rng.integers(0, N - 400); chain = rng.choice(accs, 4, replace=False)
    for k in range(3):
        for j in range(8):
            i = start + k * 40 + j * 2
            src[i], dst[i] = chain[k], rng.choice(accs); lab[i] = 1
            if k > 0: src[i] = chain[k]
df = pd.DataFrame({
    "Timestamp": (ts0 + pd.to_timedelta(t, unit="m")).strftime("%Y/%m/%d %H:%M"),
    "From Bank": rng.integers(1, 50, N), "Account": src, "To Bank": rng.integers(1, 50, N),
    "Account.1": dst, "Amount Received": amt, "Receiving Currency": cur, "Amount Paid": amt,
    "Payment Currency": cur, "Payment Format": fmt, "Is Laundering": lab})
df.to_csv("data/raw/synthetic_trans.csv", index=False)
print(df.shape, df["Is Laundering"].mean())
