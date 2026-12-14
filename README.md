# AML Transaction-Risk Model

A machine learning model that ranks transactions for money-laundering risk, built and
evaluated the way a bank's risk team would audit it: **time-based validation, no label-derived
features, calibrated probabilities, business metrics, and a reason for every alert.**

> **Read this first.** All results come from one **public synthetic dataset** (IBM AMLworld,
> HI-Small). They show the method works under strict validation. They do **not** show how it
> performs on a real institution's data. The honest next step is a backtest on a lender's own data.

## Live demo

[![AML Risk Console](docs/images/console.png)](https://esostar.github.io/AML-Risk-intelligence-system/)

- **Always-on page (GitHub Pages):** https://esostar.github.io/AML-Risk-intelligence-system/
- **Streamlit app (may take about 30 seconds to wake up after inactivity):** https://aml-risk-intelligence-system.streamlit.app/

Both show the same console: headline metrics with confidence intervals, an alert-budget explorer, and a queue of
flagged transactions with plain-English reasons and escalate / review / dismiss actions. All data is synthetic.

## Headline results (test period = most recent data, never used for training or tuning)

Model: gradient-boosted trees, 40 features, **without payment format or calendar features**
(so it does not rely on simulator artifacts).

| Measure | Result |
|---|---|
| Test transactions / laundering cases | 1,015,564 / 1,797 (base rate 0.177%) |
| PR-AUC | **0.652** (95% interval 0.635 to 0.673), about 370x random |
| ROC-AUC | 0.979 |
| At the validation-chosen threshold | precision 0.809 (0.788 to 0.834), recall 0.554 (0.536 to 0.579), about 123 alerts/day |
| Calibration | mean predicted 0.181% vs observed 0.177%; Brier 0.00087 |
| Account-level | 51.3% of laundering accounts alerted; 72.3% of alerted accounts were laundering accounts |

- Removing the four counterparty-history features roughly halves test PR-AUC (0.652 to 0.327), so the model leans heavily on this signal. See `docs/MODEL_CARD.md`.

| Alert budget | Alerts/day | Precision | Recall |
|---|---|---|---|
| top 0.01% | 10.1 | 1.000 | 0.056 |
| top 0.05% | 50.7 | 0.986 | 0.278 |
| top 0.1% | 101.5 | 0.897 | 0.506 |
| top 0.5% | 507.5 | 0.261 | 0.737 |
| top 1% | 1,015.1 | 0.140 | 0.794 |

With payment format included the model reaches PR-AUC 0.693 (0.674 to 0.715), but that feature
reflects how the simulator generates laundering, so the headline model excludes it.

Intervals come from resampling test transactions and are optimistic because accounts are correlated.
Full details: [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md). Interactive demo: see **Live demo** above.

## Does it replicate? (second dataset, nothing re-tuned)

| Setting | Test PR-AUC (95% interval) | vs random |
|---|---|---|
| HI-Small, headline | 0.652 (0.635 to 0.673) | 370x |
| LI-Small (half the laundering rate), retrained, identical settings | 0.212 (0.184 to 0.245) | 320x |
| LI-Small scored by the HI-trained model, no retraining | 0.271 (0.243 to 0.308) | 405x |

The method holds up, but absolute performance depends heavily on the dataset: on the harder LI data the model
finds far fewer laundering cases at the same alert volume. Both datasets come from the same simulator, so this does
not show real-world performance. Details and caveats: [`docs/REPLICATION.md`](docs/REPLICATION.md).

## How the model improved (every version scored on the same test period)

| Version | Change | Test PR-AUC |
|---|---|---|
| v1 | History features, 300 iterations | 0.588 |
| v2 | 700 iterations | 0.594 |
| v3 | Added velocity windows (10 min, 1 h, 24 h) | 0.587 (no gain) |
| v4 | Added round trips and amount-matched inflow | 0.634 |
| v5 | Removed day-of-week and hour | 0.693 |
| v5nopay | Also removed payment format (**headline**) | 0.652 |

The test period was inspected at each step, so figures are mildly optimistic.

## Method

- **Time split:** first 60% of time trains, next 20% tunes, last 20% tests. No random splits.
- **Point-in-time features:** each feature for a transaction uses only that transaction and earlier ones:
  account history, counterparty novelty, rolling velocity, pass-through of similar amounts, round trips.
- **Leak guards:** `features.py` fails on label-like column names, and `tests/test_no_future.py`
  proves that deleting future rows changes no feature (passes on real data).
- **Threshold and calibration** are set on the validation period only.
- **Explanations:** `src/explain.py` gives plain-English reasons per alert by replacing one feature at a time
  with a typical value. This can under-credit features that work together.

## Run it

1. Install Python 3.11 or 3.12, then in PowerShell from this folder:
   ```
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. Download `HI-Small_Trans.csv` from the IBM AMLworld dataset (follow its licence terms) into `data/raw/`.
3. Run `./run_all.ps1`, or the commands inside it one at a time. Needs roughly 8 to 16 GB of RAM and some minutes per step.

No data? `python tests/make_synthetic.py` creates a small fake file so you can check the code runs
(its results are meaningless). Exact numbers can differ slightly across library versions.

## Project layout

```
src/prepare.py          clean, sort by time, time-based split
src/features.py         point-in-time features
src/train_eval.py       train, tune on validation, report on test (+ confidence intervals)
src/error_analysis.py   who the model misses; account-level detection
src/score_external.py   score a trained model on a different dataset (no retraining)
src/explain.py          reason codes per alert
src/make_model_card.py  writes docs/MODEL_CARD.md from the real metrics
tests/                  no-future-leak test, synthetic data generator
dashboard/              demo console: aml_console.html, Streamlit wrapper, build_console.py (regenerates it from reports/)
docs/                   model card, replication note, index.html for GitHub Pages
reports/                metrics and charts from the headline run
```

## Limitations

- **Synthetic data.** Real-world performance is unknown.
- **One payment format.** Nearly everything the model catches is ACH; it catches almost none of the
  cheque, card, cash and Bitcoin laundering (about 8% of cases).
- **Account-level detection is weaker** than the transaction-level view suggests (51.3% of laundering accounts alerted).
- **Easy counterparty signal.** Normal accounts here rarely pay new counterparties.
- **No fairness assessment** (no customer attributes) and **no drift monitoring** yet.
- **Not a decision-maker.** Scores route cases to analysts; they must never freeze an account on their own.

## Next steps

Backtest on a real lender's data under an NDA; graph-based features on the full network; coverage of non-ACH laundering; drift monitoring; fraud and credit-risk models on the same template.
