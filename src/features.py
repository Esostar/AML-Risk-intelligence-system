"""STEP 2 - Point-in-time features.

RULE: every feature for a transaction may use only that transaction and EARLIER ones.
No feature may use the label (Is Laundering) - that is target leakage.
History features (counts, means, gaps, new counterparties) are computed with
cumulative operations over time-sorted data, so they never see the future.
"""
import argparse
import numpy as np, pandas as pd
from common import load, save

TX_FEATURES = ["log_amount", "amount_ratio_log", "same_currency", "cross_bank", "self_transfer",
               "hour", "dow", "payment_format", "pay_currency", "recv_currency"]

WINDOWS = {"10m": 600, "1h": 3600, "24h": 86400}
K = 1 << 32  # key spacing between accounts; far larger than any time value


def window_counts(acc, t, tiebreak, flag, windows):
    """For every row: how many rows of the SAME account with flag==1 occurred in the
    window [t-w, t) BEFORE it. Strictly causal; fully vectorised (sort + searchsorted)."""
    n = len(acc)
    order = np.lexsort((tiebreak, t, acc))
    a, tt = acc[order].astype(np.int64), t[order].astype(np.int64)
    key = a * K + tt
    cs = np.concatenate([[0], np.cumsum(flag[order], dtype=np.int64)])
    pos = np.arange(n)
    out = {}
    for name, w in windows.items():
        left = np.searchsorted(key, a * K + (tt - w), side="left")
        res = np.empty(n, dtype=np.int32)
        res[order] = cs[pos] - cs[left]
        out[name] = res
    return out


def _expanding_z(x, groups, min_count=30):
    """z-score of x versus the EXPANDING mean/std of its group, using only earlier rows."""
    g = x.groupby(groups)
    cnt = g.cumcount()
    s1 = g.cumsum() - x
    s2 = (x ** 2).groupby(groups).cumsum() - x ** 2
    mean = s1 / cnt.replace(0, np.nan)
    std = np.sqrt(((s2 / cnt.replace(0, np.nan)) - mean ** 2).clip(lower=1e-9))
    return ((x - mean) / std).where(cnt >= min_count)


def build(df: pd.DataFrame) -> pd.DataFrame:
    assert df["ts"].is_monotonic_increasing, "Data must be sorted by time"
    n = len(df)
    f = pd.DataFrame(index=df.index)

    # --- transaction-level
    f["log_amount"] = np.log1p(df["amount_paid"])
    f["amount_ratio_log"] = np.log((df["amount_received"] + 1e-6) / (df["amount_paid"] + 1e-6))
    f["same_currency"] = (df["recv_currency"] == df["pay_currency"]).astype("int8")
    f["cross_bank"] = (df["from_bank"] != df["to_bank"]).astype("int8")
    f["self_transfer"] = (df["src_id"] == df["dst_id"]).astype("int8")
    f["hour"] = df["ts"].dt.hour.astype("int8")
    f["dow"] = df["ts"].dt.dayofweek.astype("int8")
    for c in ["payment_format", "pay_currency", "recv_currency"]:
        f[c] = df[c].astype("category")

    # --- sender history (only past transactions)
    gs = df.groupby("src_id", sort=False)
    f["s_prior_count"] = gs.cumcount().astype("int32")
    s_prior_sum = gs["amount_paid"].cumsum() - df["amount_paid"]
    f["s_prior_mean"] = s_prior_sum / f["s_prior_count"].replace(0, np.nan)
    f["amt_vs_s_mean"] = df["amount_paid"] / f["s_prior_mean"]
    f["s_gap_sec"] = gs["t"].diff()

    # --- counterparty novelty / fan-out / fan-in
    new_pair = (df.groupby(["src_id", "dst_id"], sort=False).cumcount() == 0).astype("int32")
    f["new_pair"] = new_pair.astype("int8")
    f["s_unique_recv_prior"] = new_pair.groupby(df["src_id"]).cumsum() - new_pair
    f["fan_out_ratio"] = f["s_unique_recv_prior"] / f["s_prior_count"].replace(0, np.nan)
    gd = df.groupby("dst_id", sort=False)
    f["d_prior_count"] = gd.cumcount().astype("int32")
    d_prior_sum = gd["amount_received"].cumsum() - df["amount_received"]
    f["d_prior_mean"] = d_prior_sum / f["d_prior_count"].replace(0, np.nan)
    f["d_unique_send_prior"] = new_pair.groupby(df["dst_id"]).cumsum() - new_pair

    # --- cross-role history: has the sender previously RECEIVED money (pass-through)?
    idx = np.arange(n)
    ev = pd.DataFrame({
        "acc": np.concatenate([df["src_id"].values, df["dst_id"].values]),
        "i": np.concatenate([idx, idx]),
        "role": np.concatenate([np.zeros(n, "int8"), np.ones(n, "int8")]),
        "amt": np.concatenate([df["amount_paid"].values, df["amount_received"].values]),
    }).sort_values(["acc", "i", "role"], kind="stable")
    isr = (ev["role"] == 1).astype("int8")
    iss = 1 - isr
    ev["recv_cnt"] = isr.groupby(ev["acc"]).cumsum() - isr
    ev["recv_amt"] = (ev["amt"] * isr).groupby(ev["acc"]).cumsum() - ev["amt"] * isr
    ev["sent_cnt"] = iss.groupby(ev["acc"]).cumsum() - iss
    sent_ev = ev[ev["role"] == 0].set_index("i").sort_index()
    recv_ev = ev[ev["role"] == 1].set_index("i").sort_index()
    f["s_prior_recv_count"] = sent_ev["recv_cnt"].values.astype("int32")
    f["s_prior_recv_amt"] = sent_ev["recv_amt"].values
    f["s_flow_ratio"] = s_prior_sum.values / (f["s_prior_recv_amt"].values + 1.0)
    f["d_prior_sent_count"] = recv_ev["sent_cnt"].values.astype("int32")

    # --- currency-aware amount: z-score of log-amount vs EXPANDING stats of that currency
    x = f["log_amount"]
    gc = x.groupby(df["pay_currency"])
    cnt = gc.cumcount()
    s1 = gc.cumsum() - x
    s2 = (x ** 2).groupby(df["pay_currency"]).cumsum() - x ** 2
    mean = s1 / cnt.replace(0, np.nan)
    std = np.sqrt(((s2 / cnt.replace(0, np.nan)) - mean ** 2).clip(lower=1e-9))
    f["amt_z_currency"] = ((x - mean) / std).where(cnt >= 30)

    # --- rolling-window velocity (counts only, so no cross-currency summing)
    t_int = df["t"].astype("int64").values
    src, dst = df["src_id"].values, df["dst_id"].values
    ones = np.ones(n, dtype=np.int8)
    for nm, arr in window_counts(src, t_int, idx, ones, WINDOWS).items():
        f[f"s_sent_{nm}"] = arr
    for nm, arr in window_counts(dst, t_int, idx, ones, WINDOWS).items():
        f[f"d_recv_{nm}"] = arr
    acc_e = ev_unsorted_acc = np.concatenate([src, dst])
    t_e = np.concatenate([t_int, t_int])
    tb_e = np.concatenate([idx * 2, idx * 2 + 1])
    is_recv_e = np.concatenate([np.zeros(n, np.int8), np.ones(n, np.int8)])
    for nm, arr in window_counts(acc_e, t_e, tb_e, is_recv_e, WINDOWS).items():
        f[f"s_recv_{nm}"] = arr[:n]          # sender: how much it RECEIVED recently
    for nm, arr in window_counts(acc_e, t_e, tb_e, 1 - is_recv_e, WINDOWS).items():
        f[f"d_sent_{nm}"] = arr[n:]          # receiver: how much it SENT recently
    f["s_fwd_ratio_1h"] = f["s_sent_1h"] / (f["s_recv_1h"] + 1)
    f["s_fwd_ratio_24h"] = f["s_sent_24h"] / (f["s_recv_24h"] + 1)
    f["s_burst_1h_of_24h"] = f["s_sent_1h"] / (f["s_sent_24h"] + 1)

    # --- Step 5 experiment: round trips (cycles) and amount-matched pass-through
    lo, hi = np.minimum(src, dst), np.maximum(src, dst)
    fwd = (src < dst).astype("int32")
    kd = pd.DataFrame({"lo": lo, "hi": hi, "fwd": fwd})
    bwd = 1 - kd["fwd"]
    cf = kd.groupby(["lo", "hi"], sort=False)["fwd"].cumsum() - kd["fwd"]
    cb = bwd.groupby([kd["lo"], kd["hi"]], sort=False).cumsum() - bwd
    f["round_trip_prior"] = np.where(fwd == 1, cb, cf).astype("int32")  # earlier payments in the opposite direction

    def bucket(x):  # ~10% wide log-amount buckets
        return np.floor(np.log1p(np.clip(x, 0, None)) / np.log(1.1)).astype("int64") + 2
    b_paid, b_recv = bucket(df["amount_paid"].values), bucket(df["amount_received"].values)
    M = 512
    key_recv = dst.astype("int64") * M + b_recv
    qkeys = [src.astype("int64") * M + (b_paid + dl) for dl in (-1, 0, 1)]
    acc_m = np.concatenate([key_recv] + qkeys)
    t_m = np.tile(t_int, 4)
    tb_m = np.concatenate([idx * 2 + 1, idx * 2, idx * 2, idx * 2])
    flag_m = np.concatenate([np.ones(n, np.int8), np.zeros(3 * n, np.int8)])
    for nm, arr in window_counts(acc_m, t_m, tb_m, flag_m, {"1h": 3600, "24h": 86400}).items():
        # how many payments of a SIMILAR amount (+/-10%) did the sender receive recently?
        f[f"s_match_inflow_{nm}"] = arr[n:2 * n] + arr[2 * n:3 * n] + arr[3 * n:]

    # --- mobile-money extras (only when balance columns exist, e.g. PaySim). AML data is unaffected.
    if "old_balance_orig" in df.columns:
        # PRE-transaction information only
        f["bal_ratio"] = df["amount_paid"] / (df["old_balance_orig"] + 1.0)
        f["orig_zero_balance"] = (df["old_balance_orig"] <= 0).astype("int8")
        f["drains_account"] = ((df["old_balance_orig"] > 0) & (df["amount_paid"] >= df["old_balance_orig"] - 0.01)).astype("int8")
        f["dest_old_balance"] = df["old_balance_dest"]
        f["dest_zero_balance"] = (df["old_balance_dest"] <= 0).astype("int8")
        f["dest_merchant"] = df["dest_merchant"].astype("int8")
        f["amt_z_type"] = _expanding_z(f["log_amount"], df["payment_format"].astype(str))
        # POST-transaction balances: only known after the ledger is updated, so NOT available when
        # scoring a pending transaction. Kept under a post_ prefix so they can be dropped (--drop).
        f["post_err_orig"] = df["new_balance_orig"] + df["amount_paid"] - df["old_balance_orig"]
        f["post_err_dest"] = df["old_balance_dest"] + df["amount_received"] - df["new_balance_dest"]
        f["post_new_bal_orig"] = df["new_balance_orig"]
        f["post_new_bal_dest"] = df["new_balance_dest"]

    # --- leakage guard
    banned = ("label", "laund")
    assert not any(b in c.lower() for c in f.columns for b in banned), "Label-like column in features!"
    return f


def main(a):
    df = load(a.inp)
    feats = build(df)
    meta = df[["tx_id", "ts", "split", "label"]]
    out = pd.concat([meta, feats], axis=1)
    print("Features:", [c for c in feats.columns])
    print("Saved:", save(out, a.out))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--inp", default="data/interim/transactions.parquet")
    p.add_argument("--out", default="data/processed/features.parquet")
    main(p.parse_args())
