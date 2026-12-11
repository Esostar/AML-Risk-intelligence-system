"""STEP 6 - Reason codes: WHY was this transaction flagged?

For each alerted transaction we replace one feature at a time with a typical (training
median / most common) value and measure how much the score falls. Features whose
replacement lowers the score most are the reasons. This is model-agnostic and easy to
audit; SHAP can be swapped in later for interaction-aware attributions.
Limitation: one-at-a-time replacement can under-credit features that work together.
"""
import argparse
import numpy as np, pandas as pd, joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import load


def phrase(c, v):
    if pd.isna(v):
        return f"{c} not available"
    P = {
        "new_pair": lambda v: "First payment ever between these two accounts" if v == 1 else "Repeat counterparties",
        "s_gap_sec": lambda v: (f"Sender made another payment within {int(v)} seconds of the previous one" if v <= 60
                                else f"Unusual timing: {v/3600:.1f} hours since the sender's previous payment"),
        "payment_format": lambda v: f"Payment format is {v}",
        "amt_z_currency": lambda v: (f"Amount is {abs(v):.1f} standard deviations {'above' if v > 0 else 'below'} normal for this currency"
                                     if abs(v) >= 1 else "Amount sits in the typical range for this currency (blends in with normal activity)"),
        "s_match_inflow_1h": lambda v: f"Sender received {int(v)} payment(s) of a similar amount in the last hour (pass-through)",
        "s_match_inflow_24h": lambda v: f"Sender received {int(v)} payment(s) of a similar amount in the last 24 hours (pass-through)",
        "round_trip_prior": lambda v: f"Money previously flowed the opposite way between these accounts ({int(v)} time(s))",
        "fan_out_ratio": lambda v: f"Sender spreads payments over many different recipients (ratio {v:.2f})",
        "d_recv_1h": lambda v: f"Receiver got {int(v)} payment(s) in the last hour",
        "d_recv_10m": lambda v: f"Receiver got {int(v)} payment(s) in the last 10 minutes",
        "d_recv_24h": lambda v: f"Receiver got {int(v)} payment(s) in the last 24 hours",
        "s_sent_10m": lambda v: f"Sender made {int(v)} payment(s) in the last 10 minutes",
        "s_sent_1h": lambda v: f"Sender made {int(v)} payment(s) in the last hour",
        "bal_ratio": lambda v: f"Payment moves {min(v,1.0):.0%} of the sender's balance" if v >= 0.9 else f"Payment moves {v:.0%} of the sender's balance",
        "drains_account": lambda v: "Payment empties the sender's account" if v == 1 else "Payment leaves money in the account",
        "orig_zero_balance": lambda v: "Sender's balance is zero before the payment" if v == 1 else "Sender has a balance",
        "dest_zero_balance": lambda v: "Receiving account was empty before this payment" if v == 1 else "Receiving account already held money",
        "dest_merchant": lambda v: "Recipient is a merchant" if v == 1 else "Recipient is an individual customer account",
        "dest_old_balance": lambda v: f"Receiving account balance before the payment: {v:,.0f}",
        "amt_z_type": lambda v: (f"Amount is {abs(v):.1f} standard deviations {'above' if v > 0 else 'below'} normal for this transaction type" if abs(v) >= 1 else "Amount is typical for this transaction type"),
        "s_sent_24h": lambda v: f"Sender made {int(v)} payment(s) in the last 24 hours",
    }
    if c in P:
        return P[c](v)
    return f"{c} = {v:.3g}" if isinstance(v, (int, float, np.number)) else f"{c} = {v}"


def main(a):
    sfx = f"_{a.tag}" if a.tag else ""
    b = joblib.load(f"models/aml_model{sfx}.joblib")
    model, feats, thr, iso = b["model"], b["features"], b["threshold"], b["calibrator"]
    d = load(a.feat)
    tr, te = d[d.split == "train"], d[d.split == "test"].copy()

    bg = {c: (tr[c].mode().iloc[0] if str(d[c].dtype) == "category" else tr[c].median()) for c in feats}
    te["score"] = model.predict_proba(te[feats])[:, 1]
    alerts = te[te.score >= thr]
    print(f"Alerts in test period: {len(alerts)}")
    s = alerts.sample(min(len(alerts), a.n), random_state=0).reset_index(drop=True)

    X = s[feats].copy()
    base = model.predict_proba(X)[:, 1]
    eff = np.zeros((len(X), len(feats)))
    for j, c in enumerate(feats):
        Xc = X.copy()
        if str(X[c].dtype) == "category":
            Xc[c] = pd.Categorical([bg[c]] * len(Xc), categories=X[c].cat.categories)
        else:
            Xc[c] = bg[c]
        eff[:, j] = base - model.predict_proba(Xc)[:, 1]

    rows = []
    for i in range(len(s)):
        top = np.argsort(-eff[i])[:3]
        r = dict(tx_id=int(s.tx_id[i]), true_label=int(s.label[i]), score=float(base[i]),
                 calibrated_probability=float(iso.predict([base[i]])[0]))
        for k, j in enumerate(top, 1):
            c = feats[j]
            r[f"reason_{k}"] = phrase(c, s.loc[i, c])
            r[f"reason_{k}_feature"], r[f"reason_{k}_effect"] = c, float(eff[i, j])
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(f"reports/alert_reasons{sfx}.csv", index=False)

    freq = pd.Series([r[f"reason_{k}_feature"] for r in rows for k in (1, 2, 3)]).value_counts() / len(rows)
    freq.rename("share_of_alerts_where_top3_reason").to_csv(f"reports/reason_frequency{sfx}.csv")
    top = freq.head(12)[::-1]
    plt.figure(figsize=(7, 4.5)); plt.barh(top.index, top.values * 100)
    plt.xlabel("% of alerts where this is a top-3 reason"); plt.title("Why transactions are flagged")
    plt.tight_layout(); plt.savefig(f"reports/reason_frequency{sfx}.png", dpi=150)
    print("\nMost common reasons:\n", (freq.head(10) * 100).round(1).to_string())
    print(f"\nSaved reports/alert_reasons{sfx}.csv (+ reason_frequency)")
    print("\nExample:\n", out.iloc[0][["score", "reason_1", "reason_2", "reason_3"]].to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--feat", default="data/processed/features.parquet")
    p.add_argument("--tag", default="")
    p.add_argument("--n", type=int, default=1000, help="alerts to explain")
    main(p.parse_args())
