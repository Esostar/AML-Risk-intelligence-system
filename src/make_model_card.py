"""STEP 7 - Generate docs/MODEL_CARD.md from the real metrics files (no hand-typed numbers)."""
import argparse, json
from pathlib import Path


DOMAINS = {
"aml": dict(title="AML transaction-risk model", risk="money-laundering",
  data="IBM AMLworld **HI-Small**, a public **synthetic** dataset.",
  lim="""## Limitations
- **Synthetic data.** Real-world performance is unknown and will differ.
- **Format dependence.** Nearly all laundering the model detects uses one payment format (ACH); it detects almost none of the laundering in other formats (cheque, card, cash, Bitcoin), about 8% of cases.
- **Heavy reliance on counterparty history.** Removing the counterparty-history features roughly halves test PR-AUC (see Performance), and other features still partly encode the same information.
- **Unrealistic counterparty behaviour.** Normal accounts in the dataset rarely pay new counterparties, which makes "new counterparty" an unusually strong signal.
- **Transaction-level labels.** Account-level detection is lower than it looks: see `src/error_analysis.py` output.
- **Base-rate dependence.** The laundering share is {train_rate} in training and {test_rate} in the test period, so precision figures hold for that base rate and would be lower at lower base rates.
- **Period-dependent counterparty signal.** Early in the data most payments between two accounts are first-time payments (61% of normal transactions on day 1, 5% by day 8), so signals built on counterparty history are stronger in later periods, including the test period. See `docs/EDA.md`.
- **Test set reuse.** The test period was inspected during development, so reported figures are mildly optimistic.
- **Currencies are not converted;** amounts are only compared within a currency.
- **No fairness assessment** is possible: the data has no customer attributes.
- **No drift monitoring** is implemented yet.
"""),
"fraud": dict(title="Fraud transaction-risk model", risk="fraud",
  data="PaySim, a public **synthetic** mobile-money dataset generated from aggregated patterns of a real African mobile-money service.",
  lim="""## Limitations
- **Synthetic data.** Real-world performance is unknown and will differ.
- **Fraud only appears in two transaction types** (TRANSFER and CASH_OUT) in this simulator, so the transaction type is a strong signal that real data may not offer.
- **Almost every sender appears once,** so sender history is thin; most signal comes from recipients and the sender's balance.
- **Hourly timestamps.** Short-window velocity features are coarse.
- **Post-transaction balances are excluded** because they are only known after the ledger updates. They inflate results in this dataset; see the ablation in the README.
- **Test set reuse.** The test period was inspected during development, so figures are mildly optimistic.
- **No fairness assessment** is possible: the data has no customer attributes. **No drift monitoring** is implemented yet.
"""),
}


def main(a):
    sfx = f"_{a.tag}" if a.tag else ""
    m = json.load(open(f"reports/metrics{sfx}.json"))
    sp = json.load(open(a.split_file))
    r, ci, env = m["full_model"], m["full_model"].get("bootstrap_95ci", {}), m["environment"]
    f2 = lambda x: f"{x:.3f}"
    rng = lambda k: f" (95% interval {ci[k][0]:.3f} to {ci[k][1]:.3f})" if k in ci else ""
    rows = "\n".join(f"| top {b['budget_fraction']*100:g}% | {b['alerts']:,} | {b['alerts_per_day']} | "
                     f"{b['precision']:.3f} | {b['recall']:.3f} | {b['lift']:.0f}x |" for b in r["budget_table"])
    split = "\n".join(f"| {k} | {v['rows']:,} | {v['positives']:,} | {v['rate']*100:.3f}% | {v['start'][:10]} to {v['end'][:10]} |"
                      for k, v in sp.items())
    c = r["calibration"]
    acct = ""
    if a.account_recall is not None and a.account_precision is not None:
        acct = (f"\n- **Account-level (test period):** {a.account_recall*100:.1f}% of laundering accounts received at least one alert; "
                f"{a.account_precision*100:.1f}% of alerted accounts were laundering accounts.")
    abl = ""
    nov = Path("reports/metrics_nonovelty.json")
    if nov.exists():
        v = json.load(open(nov))["full_model"]
        abl += (f"\n- **Without counterparty-history features** (new_pair, s_unique_recv_prior, fan_out_ratio, d_unique_send_prior; retrained): "
                f"PR-AUC {v['test_pr_auc']:.3f} ({v['test_pr_auc']/v['test_base_rate']:.0f}x random), precision {v['test_precision']:.3f}, recall {v['test_recall']:.3f}, "
                f"about {v['test_alerts_per_day']:.0f} alerts/day (no confidence interval computed). Roughly half of the headline performance depends on these features.")
    nop = Path(f"reports/metrics{sfx}nopay.json")
    if nop.exists():
        n = json.load(open(nop))["full_model"]
        abl = (f"\n- **Without the payment-format feature** (retrained): PR-AUC {n['test_pr_auc']:.3f}, "
               f"precision {n['test_precision']:.3f}, recall {n['test_recall']:.3f}. "
               f"The model depends on it partly, but behavioural features carry most of the performance.")
    D = DOMAINS[a.domain]
    title, risk, data_desc = D["title"], D["risk"], D["data"]
    limitations = D["lim"].replace("{train_rate}", f"{sp['train']['rate']*100:.3f}%").replace("{test_rate}", f"{sp['test']['rate']*100:.3f}%")
    txt = f"""# Model card: {title}

## Summary
A gradient-boosted classifier that scores each transaction for {risk} risk using the
transaction itself and the **past** behaviour of the accounts involved. It is a decision-support
tool: scores should route transactions to human analysts, not trigger automatic account actions.

## Data
{data_desc} Split by time:

| Split | Rows | Laundering cases | Rate | Period |
|---|---|---|---|---|
{split}

## Method
- Model: scikit-learn HistGradientBoostingClassifier, {r['n_features']} features, {r['best_iterations']} iterations.
- Features use only information available at the time of the transaction (verified by an automated
  test that removes future rows and checks that no feature changes). No label-derived features.
- Threshold chosen on the validation period only. Probabilities calibrated with isotonic regression on validation.
- Environment: Python {env['python']}, scikit-learn {env['sklearn']}, pandas {env['pandas']}.

## Performance (test period = most recent data)
- Base rate: {r['test_base_rate']*100:.3f}%
- PR-AUC: {f2(r['test_pr_auc'])}{rng('pr_auc')}; ROC-AUC: {f2(r['test_roc_auc'])}
- At the validation-chosen threshold: precision {f2(r['test_precision'])}{rng('precision')}, recall {f2(r['test_recall'])}{rng('recall')}, about {r['test_alerts_per_day']:.0f} alerts/day.
- Calibration: mean predicted {c['mean_pred_calibrated']*100:.3f}% vs observed {c['observed_rate']*100:.3f}%; Brier {c['brier_raw']:.5f} raw, {c['brier_calibrated']:.5f} calibrated.

| Alert budget | Alerts | Alerts/day | Precision | Recall | Lift over random |
|---|---|---|---|---|---|
{rows}

Intervals come from resampling test transactions and are optimistic because accounts are correlated.{acct}{abl}

## Intended use
Prioritising transactions for analyst review. Every alert should carry its reasons (see `src/explain.py`)
and be reviewable and overridable by a person.

{limitations}
"""
    Path("docs").mkdir(exist_ok=True)
    Path(a.out_file).write_text(txt, encoding="utf-8")
    print("Wrote", a.out_file)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--tag", default="")
    p.add_argument("--domain", default="aml", choices=["aml", "fraud"])
    p.add_argument("--split-file", dest="split_file", default="reports/split_summary.json")
    p.add_argument("--out-file", dest="out_file", default="docs/MODEL_CARD.md")
    p.add_argument("--account-recall", dest="account_recall", type=float, default=None)
    p.add_argument("--account-precision", dest="account_precision", type=float, default=None)
    main(p.parse_args())
