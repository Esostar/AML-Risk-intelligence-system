"""STEP 1 - Load raw transactions, clean, sort by time, create a TIME-BASED split.

Why a time split: in production a model scores future transactions. Random splits
let the model peek at the future and overstate performance.
Split: first 60% of time = train, next 20% = validation, last 20% = test.
"""
import argparse, json
import numpy as np, pandas as pd
from common import save

RENAME = {
    "Timestamp": "timestamp", "From Bank": "from_bank", "Account": "src",
    "To Bank": "to_bank", "Account.1": "dst", "Amount Received": "amount_received",
    "Receiving Currency": "recv_currency", "Amount Paid": "amount_paid",
    "Payment Currency": "pay_currency", "Payment Format": "payment_format",
    "Is Laundering": "label",
}


def main(a):
    df = pd.read_csv(a.raw, nrows=a.nrows)
    df = df.rename(columns=RENAME)
    missing = set(RENAME.values()) - set(df.columns)
    assert not missing, f"Unexpected columns, missing: {missing}"

    df["ts"] = pd.to_datetime(df["timestamp"], format="%Y/%m/%d %H:%M")
    df = df.drop(columns="timestamp").sort_values("ts", kind="stable").reset_index(drop=True)
    df["t"] = (df["ts"] - df["ts"].iloc[0]).dt.total_seconds()

    # Integer account ids (faster and smaller than hex strings)
    n = len(df)
    codes, _ = pd.factorize(pd.concat([df["src"], df["dst"]], ignore_index=True))
    df["src_id"], df["dst_id"] = codes[:n].astype("int32"), codes[n:].astype("int32")
    df = df.drop(columns=["src", "dst"])
    df["label"] = df["label"].astype("int8")
    df.insert(0, "tx_id", np.arange(n, dtype="int64"))

    # Time-based split (by timestamp so identical timestamps never straddle a boundary)
    t_train_end = df["ts"].iloc[int(n * 0.60)]
    t_val_end = df["ts"].iloc[int(n * 0.80)]
    df["split"] = np.where(df["ts"] <= t_train_end, "train",
                   np.where(df["ts"] <= t_val_end, "val", "test"))

    summary = {}
    for s in ["train", "val", "test"]:
        d = df[df.split == s]
        summary[s] = dict(rows=int(len(d)), positives=int(d.label.sum()),
                          rate=float(d.label.mean()), start=str(d.ts.min()), end=str(d.ts.max()))
        if d.label.sum() < 100:
            print(f"WARNING: only {int(d.label.sum())} positives in {s}; metrics will be noisy.")
    print(json.dumps(summary, indent=2))
    print("Saved:", save(df, a.out))
    json.dump(summary, open(a.summary, "w"), indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/raw/HI-Small_Trans.csv")
    p.add_argument("--out", default="data/interim/transactions.parquet")
    p.add_argument("--summary", default="reports/split_summary.json")
    p.add_argument("--nrows", type=int, default=None, help="Smoke tests only. NEVER use for results.")
    main(p.parse_args())
