"""STEP 4b - Who does the model miss, and does it catch RINGS (accounts), not just transactions?

Run AFTER train_eval.py. Uses the saved model and the test period only. It does not
change the model; it explains it. Findings guide the next feature work.
"""
import argparse
import numpy as np, pandas as pd, joblib
from common import load


def main(a):
    sfx = f"_{a.tag}" if a.tag else ""
    b = joblib.load(f"models/aml_model{sfx}.joblib")
    model, feats, thr = b["model"], b["features"], b["threshold"]
    d = load(a.feat)
    te = d[d.split == "test"].reset_index(drop=True)
    ids = load(a.inter)[["tx_id", "src_id", "dst_id"]]
    te = te.merge(ids, on="tx_id", how="left")
    te["score"] = model.predict_proba(te[feats])[:, 1]
    te["alert"] = te["score"] >= thr

    pos = te[te.label == 1]
    caught, missed = pos[pos.alert], pos[~pos.alert]
    print(f"Test positives: {len(pos)} | caught {len(caught)} ({len(caught)/len(pos):.1%}) | missed {len(missed)}")

    # 1) profile of missed vs caught vs normal
    def prof(x):
        return pd.Series({
            "n": len(x),
            "sender_has_no_history": (x.s_prior_count == 0).mean(),
            "receiver_has_no_history": (x.d_prior_count == 0).mean(),
            "new_counterparty_pair": x.new_pair.mean(),
            "median_amt_z": x.amt_z_currency.median(),
            "median_gap_sec": x.s_gap_sec.median(),
            "median_sender_sent_24h": x.s_sent_24h.median() if "s_sent_24h" in x else np.nan,
        })
    table = pd.concat({"caught": prof(caught), "missed": prof(missed),
                       "normal (sample)": prof(te[te.label == 0].sample(min(200000, int((te.label == 0).sum())), random_state=0))}, axis=1)
    print("\nProfile of caught vs missed vs normal:\n", table.round(3).to_string())
    print("\nPayment format mix (share of each group):")
    mix = pd.concat({"caught": caught.payment_format.value_counts(normalize=True),
                     "missed": missed.payment_format.value_counts(normalize=True)}, axis=1).fillna(0)
    print(mix.round(3).to_string())

    # 2) ring/account-level view
    L = set(pos.src_id) | set(pos.dst_id)
    A = set(te.loc[te.alert, "src_id"]) | set(te.loc[te.alert, "dst_id"])
    hit = L & A
    print(f"\nAccount-level (test period): positive-label accounts {len(L)}, alerted accounts {len(A)}")
    print(f"  Positive-label accounts with at least one alert: {len(hit)/len(L):.1%}")
    print(f"  Alerted accounts that are positive-label accounts: {len(hit)/max(len(A),1):.1%}")

    missed.sample(min(200, len(missed)), random_state=0).to_csv(f"reports/missed_positives_sample{sfx}.csv", index=False)
    print(f"\nSaved reports/missed_positives_sample{sfx}.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--feat", default="data/processed/features.parquet")
    p.add_argument("--inter", default="data/interim/transactions.parquet")
    p.add_argument("--tag", default="")
    main(p.parse_args())
