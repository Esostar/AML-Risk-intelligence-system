"""FRAUD STEP 1 - Load PaySim mobile-money transactions into the same schema the AML pipeline uses,
then create a TIME-BASED split (first 60% of time = train, next 20% = validation, last 20% = test).

Notes
- 'step' is one hour, so timestamps are hourly: 10-minute windows are not meaningful here.
- isFlaggedFraud is dropped: it is a simulator business rule, not an observable transaction attribute.
"""
import argparse, json
import numpy as np, pandas as pd
from common import save


def main(a):
    df = pd.read_csv(a.raw, nrows=a.nrows)
    need = {"step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
            "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud"}
    assert not (need - set(df.columns)), f"Missing columns: {need - set(df.columns)}"
    df = df.drop(columns=[c for c in ["isFlaggedFraud"] if c in df.columns])
    df["ts"] = pd.Timestamp("2022-01-01") + pd.to_timedelta(df["step"], unit="h")
    df = df.sort_values("ts", kind="stable").reset_index(drop=True)
    n = len(df)
    codes, _ = pd.factorize(pd.concat([df["nameOrig"], df["nameDest"]], ignore_index=True))
    out = pd.DataFrame({
        "tx_id": np.arange(n, dtype="int64"), "ts": df["ts"],
        "t": (df["ts"] - df["ts"].iloc[0]).dt.total_seconds(),
        "from_bank": np.zeros(n, "int32"), "to_bank": np.zeros(n, "int32"),
        "src_id": codes[:n].astype("int32"), "dst_id": codes[n:].astype("int32"),
        "amount_paid": df["amount"].astype("float64"), "amount_received": df["amount"].astype("float64"),
        "pay_currency": "LOCAL", "recv_currency": "LOCAL", "payment_format": df["type"].astype(str),
        "old_balance_orig": df["oldbalanceOrg"].astype("float64"), "new_balance_orig": df["newbalanceOrig"].astype("float64"),
        "old_balance_dest": df["oldbalanceDest"].astype("float64"), "new_balance_dest": df["newbalanceDest"].astype("float64"),
        "dest_merchant": df["nameDest"].astype(str).str.startswith("M").astype("int8"),
        "label": df["isFraud"].astype("int8")})
    t_tr, t_va = out["ts"].iloc[int(n * 0.60)], out["ts"].iloc[int(n * 0.80)]
    out["split"] = np.where(out["ts"] <= t_tr, "train", np.where(out["ts"] <= t_va, "val", "test"))
    summary = {}
    for s in ["train", "val", "test"]:
        d = out[out.split == s]
        summary[s] = dict(rows=int(len(d)), positives=int(d.label.sum()), rate=float(d.label.mean()),
                          start=str(d.ts.min()), end=str(d.ts.max()))
        if d.label.sum() < 100:
            print(f"WARNING: only {int(d.label.sum())} positives in {s}.")
    print(json.dumps(summary, indent=2))
    print("Fraud by transaction type:\n", out.groupby("payment_format")["label"].agg(["size", "sum"]).to_string())
    print("Unique senders / rows:", out.src_id.nunique(), "/", n, "(if close to 1, sender history will be thin)")
    print("Saved:", save(out, a.out))
    json.dump(summary, open(a.summary, "w"), indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/raw/PS_20174392719_1491204439457_log.csv")
    p.add_argument("--out", default="data/interim/paysim.parquet")
    p.add_argument("--summary", default="reports/split_summary_paysim.json")
    p.add_argument("--nrows", type=int, default=None, help="smoke tests only")
    main(p.parse_args())
