# Model card: AML transaction-risk model

## Summary
A gradient-boosted classifier that scores each transaction for money-laundering risk using the
transaction itself and the **past** behaviour of the accounts involved. It is a decision-support
tool: scores should route transactions to human analysts, not trigger automatic account actions.

## Data
IBM AMLworld **HI-Small**, a public **synthetic** dataset. Split by time:

| Split | Rows | Laundering cases | Rate | Period |
|---|---|---|---|---|
| train | 3,047,216 | 2,299 | 0.075% | 2022-09-01 to 2022-09-06 |
| val | 1,015,565 | 1,081 | 0.106% | 2022-09-06 to 2022-09-08 |
| test | 1,015,564 | 1,797 | 0.177% | 2022-09-08 to 2022-09-18 |

## Method
- Model: scikit-learn HistGradientBoostingClassifier, 40 features, 700 iterations.
- Features use only information available at the time of the transaction (verified by an automated
  test that removes future rows and checks that no feature changes). No label-derived features.
- Threshold chosen on the validation period only. Probabilities calibrated with isotonic regression on validation.
- Environment: Python 3.9.13, scikit-learn 1.6.1, pandas 2.3.0+4.g1dfc98e16a.

## Performance (test period = most recent data)
- Base rate: 0.177%
- PR-AUC: 0.652 (95% interval 0.635 to 0.673); ROC-AUC: 0.979
- At the validation-chosen threshold: precision 0.809 (95% interval 0.788 to 0.834), recall 0.554 (95% interval 0.536 to 0.579), about 123 alerts/day.
- Calibration: mean predicted 0.181% vs observed 0.177%; Brier 0.00103 raw, 0.00087 calibrated.

| Alert budget | Alerts | Alerts/day | Precision | Recall | Lift over random |
|---|---|---|---|---|---|
| top 0.01% | 101 | 10.1 | 1.000 | 0.056 | 565x |
| top 0.05% | 507 | 50.7 | 0.986 | 0.278 | 557x |
| top 0.1% | 1,015 | 101.5 | 0.897 | 0.506 | 507x |
| top 0.5% | 5,077 | 507.5 | 0.261 | 0.737 | 147x |
| top 1% | 10,155 | 1015.1 | 0.140 | 0.794 | 79x |

Intervals come from resampling test transactions and are optimistic because accounts are correlated.
- **Account-level (test period):** 51.3% of laundering accounts received at least one alert; 72.3% of alerted accounts were laundering accounts.
- **Without counterparty-history features** (new_pair, s_unique_recv_prior, fan_out_ratio, d_unique_send_prior; retrained): PR-AUC 0.327 (185x random), precision 0.473, recall 0.321, about 122 alerts/day (no confidence interval computed). Roughly half of the headline performance depends on these features.

## Intended use
Prioritising transactions for analyst review. Every alert should carry its reasons (see `src/explain.py`)
and be reviewable and overridable by a person.

## Limitations
- **Synthetic data.** Real-world performance is unknown and will differ.
- **Format dependence.** Nearly all laundering the model detects uses one payment format (ACH); it detects almost none of the laundering in other formats (cheque, card, cash, Bitcoin), about 8% of cases.
- **Heavy reliance on counterparty history.** Removing the counterparty-history features roughly halves test PR-AUC (see Performance), and other features still partly encode the same information.
- **Unrealistic counterparty behaviour.** Normal accounts in the dataset rarely pay new counterparties, which makes "new counterparty" an unusually strong signal.
- **Transaction-level labels.** Account-level detection is lower than it looks: see `src/error_analysis.py` output.
- **Base-rate dependence.** The laundering share is 0.075% in training and 0.177% in the test period, so precision figures hold for that base rate and would be lower at lower base rates.
- **Period-dependent counterparty signal.** Early in the data most payments between two accounts are first-time payments (61% of normal transactions on day 1, 5% by day 8), so signals built on counterparty history are stronger in later periods, including the test period. See `docs/EDA.md`.
- **Test set reuse.** The test period was inspected during development, so reported figures are mildly optimistic.
- **Currencies are not converted;** amounts are only compared within a currency.
- **No fairness assessment** is possible: the data has no customer attributes.
- **No drift monitoring** is implemented yet.

