"""STEP 3 - Train on TRAIN, tune on VAL, report once on TEST (the future).

Reports business-relevant metrics (precision/recall at alert budgets, alerts per day,
lift over random), not just AUC. Optional --ablation compares against a model that
only sees single-transaction features (no history) to show what history adds.
"""
import argparse, json, platform
import numpy as np, pandas as pd, joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve,
                             brier_score_loss)
from sklearn.inspection import permutation_importance
from common import load
from features import TX_FEATURES

BUDGETS = [0.0001, 0.0005, 0.001, 0.005, 0.01]


def make(iters, lr):
    return HistGradientBoostingClassifier(max_iter=iters, learning_rate=lr, max_leaf_nodes=31,
                                          min_samples_leaf=50, l2_regularization=1.0,
                                          early_stopping=False, categorical_features="from_dtype",
                                          random_state=42)


def weights(y, pos_w):
    return np.where(y == 1, pos_w, 1.0)


def best_iters(model, Xv, yv, step=10):
    best = (-1.0, 1)
    for i, p in enumerate(model.staged_predict_proba(Xv), 1):
        if i % step == 0 or i == model.n_iter_:
            ap = average_precision_score(yv, p[:, 1])
            if ap > best[0]:
                best = (ap, i)
    return best[1], best[0]


def budget_table(y, s, days):
    order = np.argsort(-s, kind="stable")
    ys = y[order]
    base, pos, n = y.mean(), y.sum(), len(y)
    rows = []
    for fr in BUDGETS:
        k = max(1, int(fr * n))
        tp = ys[:k].sum()
        rows.append(dict(budget_fraction=fr, alerts=k, alerts_per_day=round(k / days, 1),
                         precision=float(tp / k), recall=float(tp / pos), lift=float((tp / k) / base)))
    return rows


def bootstrap_ci(y, s, thr, reps, seed=0):
    """95% intervals by resampling test transactions. Optimistic: accounts are correlated."""
    rng = np.random.default_rng(seed); n = len(y)
    out = {"pr_auc": [], "precision": [], "recall": []}
    for _ in range(reps):
        i = rng.integers(0, n, n); yy, ss = y[i], s[i]
        p = ss >= thr; tp = (p & (yy == 1)).sum()
        out["pr_auc"].append(average_precision_score(yy, ss))
        out["precision"].append(tp / max(p.sum(), 1)); out["recall"].append(tp / max(yy.sum(), 1))
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in out.items()}


def fit_eval(tr, va, te, cols, a, tag):
    Xtr, ytr = tr[cols], tr["label"].values
    Xva, yva = va[cols], va["label"].values
    Xte, yte = te[cols], te["label"].values
    m = make(a.iters, a.lr).fit(Xtr, ytr, sample_weight=weights(ytr, a.pos_weight))
    n_best, ap_val = best_iters(m, Xva, yva)
    if n_best < a.iters:  # refit at best iteration so predict_proba == chosen model
        m = make(n_best, a.lr).fit(Xtr, ytr, sample_weight=weights(ytr, a.pos_weight))
    sv, st = m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1]

    prec, rec, thr = precision_recall_curve(yva, sv)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    t_star = float(thr[int(np.argmax(f1))])  # chosen on VALIDATION only
    pred = st >= t_star
    tp = int((pred & (yte == 1)).sum())
    days = max((te["ts"].max() - te["ts"].min()).total_seconds() / 86400, 1.0)

    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(sv, yva)
    st_cal = iso.predict(st)
    res = dict(
        tag=tag, n_features=len(cols), best_iterations=int(n_best), val_pr_auc=float(ap_val),
        test_pr_auc=float(average_precision_score(yte, st)), test_roc_auc=float(roc_auc_score(yte, st)),
        test_base_rate=float(yte.mean()), threshold_from_val=t_star,
        test_precision=float(tp / max(pred.sum(), 1)), test_recall=float(tp / max(yte.sum(), 1)),
        test_alerts=int(pred.sum()), test_alerts_per_day=float(pred.sum() / days),
        budget_table=budget_table(yte, st, days),
        calibration=dict(mean_pred_raw=float(st.mean()), mean_pred_calibrated=float(st_cal.mean()),
                         observed_rate=float(yte.mean()),
                         brier_raw=float(brier_score_loss(yte, st)),
                         brier_calibrated=float(brier_score_loss(yte, st_cal))),
    )
    if a.bootstrap:
        res['bootstrap_95ci'] = bootstrap_ci(yte, st, t_star, a.bootstrap)
    return m, iso, st, res


def main(a):
    sfx = f"_{a.tag}" if a.tag else ""
    d = load(a.inp)
    tr, va, te = (d[d.split == s] for s in ["train", "val", "test"])
    full = [c for c in d.columns if c not in ("tx_id", "ts", "split", "label") and c not in a.drop]
    assert "label" not in full
    m, iso, st, res = fit_eval(tr, va, te, full, a, "full_features")
    out = dict(full_model=res)

    if a.ablation:
        _, _, _, r2 = fit_eval(tr, va, te, [c for c in TX_FEATURES if c not in a.drop], a, "transaction_only")
        out["ablation_transaction_only"] = r2

    # permutation importance on validation: all positives + a sample of negatives
    rng = np.random.default_rng(0)
    pos = va[va.label == 1]
    neg = va[va.label == 0].sample(min(len(va[va.label == 0]), a.perm_negatives), random_state=0)
    sub = pd.concat([pos, neg])
    pi = permutation_importance(m, sub[full], sub["label"], scoring="average_precision",
                                n_repeats=3, random_state=0)
    imp = sorted(zip(full, pi.importances_mean), key=lambda x: -x[1])
    out["permutation_importance_val_subsample"] = [dict(feature=k, drop_in_pr_auc=float(v)) for k, v in imp]

    # PR curve on test
    pr, rc, _ = precision_recall_curve(te["label"].values, st)
    plt.figure(figsize=(6, 4.5)); plt.plot(rc, pr, label=f"model (PR-AUC {res['test_pr_auc']:.3f})")
    plt.axhline(res["test_base_rate"], ls="--", c="grey", label="random (base rate)")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Test set (future data)")
    plt.legend(); plt.tight_layout(); plt.savefig(f"reports/pr_curve_test{sfx}.png", dpi=150)

    out["environment"] = dict(python=platform.python_version(), sklearn=sklearn.__version__,
                              pandas=pd.__version__, numpy=np.__version__)
    out["params"] = vars(a)
    json.dump(out, open(f"reports/metrics{sfx}.json", "w"), indent=2)
    joblib.dump(dict(model=m, calibrator=iso, features=full, threshold=res["threshold_from_val"]),
                f"models/aml_model{sfx}.joblib")

    r = res
    print(f"\nTEST (future data) | base rate {r['test_base_rate']:.5f}")
    print(f"PR-AUC {r['test_pr_auc']:.4f} | ROC-AUC {r['test_roc_auc']:.4f}")
    print(f"At val-chosen threshold: precision {r['test_precision']:.3f}, recall {r['test_recall']:.3f}, "
          f"alerts/day {r['test_alerts_per_day']:.0f}")
    print(pd.DataFrame(r["budget_table"]).to_string(index=False))
    print("Calibration:", r["calibration"])
    if "bootstrap_95ci" in r: print("95% CI:", r["bootstrap_95ci"])
    if a.ablation:
        print("Ablation (transaction-only) test PR-AUC:", round(out["ablation_transaction_only"]["test_pr_auc"], 4))
    print("Top features:", [x["feature"] for x in out["permutation_importance_val_subsample"][:6]])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--inp", default="data/processed/features.parquet")
    p.add_argument("--iters", type=int, default=300)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--pos-weight", dest="pos_weight", type=float, default=10.0)
    p.add_argument("--perm-negatives", dest="perm_negatives", type=int, default=200000)
    p.add_argument("--ablation", action="store_true")
    p.add_argument("--drop", nargs="*", default=[], help="feature names to remove")
    p.add_argument("--tag", default="", help="suffix for output files")
    p.add_argument("--bootstrap", type=int, default=0, help="bootstrap reps for 95%% CIs")
    main(p.parse_args())
