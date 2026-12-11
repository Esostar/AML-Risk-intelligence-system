"""Evaluate an ALREADY-TRAINED model on a DIFFERENT dataset, with no retraining and no re-tuning.
The threshold is the one chosen on the original validation period. This is the harder test:
'trained on one simulated world, scored on another'."""
import argparse, json
import numpy as np, pandas as pd, joblib
from sklearn.metrics import average_precision_score, roc_auc_score
from common import load
from train_eval import budget_table, bootstrap_ci


def main(a):
    b = joblib.load(f"models/aml_model_{a.model_tag}.joblib")
    model, feats, thr = b["model"], b["features"], b["threshold"]
    d = load(a.feat)
    if a.part != "all":
        d = d[d.split == a.part]
    y, s = d["label"].values, model.predict_proba(d[feats])[:, 1]
    days = max((d["ts"].max() - d["ts"].min()).total_seconds() / 86400, 1.0)
    pred = s >= thr
    tp = int((pred & (y == 1)).sum())
    res = dict(model=a.model_tag, evaluated_on=a.feat, part=a.part, rows=int(len(y)), positives=int(y.sum()),
               base_rate=float(y.mean()), pr_auc=float(average_precision_score(y, s)),
               roc_auc=float(roc_auc_score(y, s)), threshold_from_original_validation=float(thr),
               precision=float(tp / max(pred.sum(), 1)), recall=float(tp / max(y.sum(), 1)),
               alerts_per_day=float(pred.sum() / days), budget_table=budget_table(y, s, days))
    if a.bootstrap:
        res["bootstrap_95ci"] = bootstrap_ci(y, s, thr, a.bootstrap)
    json.dump(res, open(f"reports/transfer_{a.name}.json", "w"), indent=2)
    print(f"\nTRANSFER: model {a.model_tag} scored on {a.name} ({a.part}) | rows {res['rows']:,} | positives {res['positives']:,} | base rate {res['base_rate']:.5f}")
    print(f"PR-AUC {res['pr_auc']:.4f} | ROC-AUC {res['roc_auc']:.4f}")
    print(f"At the ORIGINAL threshold: precision {res['precision']:.3f}, recall {res['recall']:.3f}, alerts/day {res['alerts_per_day']:.0f}")
    print(pd.DataFrame(res["budget_table"]).to_string(index=False))
    if a.bootstrap:
        print("95% CI:", res["bootstrap_95ci"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model-tag", dest="model_tag", required=True)
    p.add_argument("--feat", required=True)
    p.add_argument("--name", required=True, help="label for output file, e.g. li")
    p.add_argument("--part", default="all", choices=["all", "train", "val", "test"])
    p.add_argument("--bootstrap", type=int, default=0)
    main(p.parse_args())
