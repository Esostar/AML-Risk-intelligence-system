# Exploratory data analysis

Computed on the **training and validation periods only**. The test period was not inspected, so it can still judge the model fairly.
Regenerate with `python src/eda.py`.

## Overview
- 4,062,781 transactions, 513,888 accounts, 2022-09-01 to 2022-09-08
- Missing values: 0; duplicate rows: 3; non-positive amounts: 0
- Self-transfers: 14.02%; same-currency: 98.6%; cross-bank: 84.0%

## Class balance
| Split | Rows | Positives | Rate |
|---|---|---|---|
| train | 3,047,216 | 2,299 | 0.075% |
| val | 1,015,565 | 1,081 | 0.106% |

![Daily volume and positive rate](../reports/eda/daily_rate.png)

## Mix by payment format
| Format | Share of rows | Positive rate | Share of positives |
|---|---|---|---|
| Cheque | 35.8% | 0.017% | 7.5% |
| Credit Card | 25.4% | 0.016% | 5.0% |
| Reinvestment | 11.8% | 0.000% | 0.0% |
| ACH | 11.4% | 0.613% | 83.7% |
| Cash | 9.4% | 0.022% | 2.5% |
| Wire | 3.3% | 0.000% | 0.0% |
| Bitcoin | 2.9% | 0.037% | 1.3% |

![Positive rate by payment format](../reports/eda/by_format.png)

## Amounts and behaviour
![Amount distribution](../reports/eda/amounts.png)
![Counterparty novelty and timing](../reports/eda/behaviour.png)
![Counterparty novelty by day](../reports/eda/new_pair_by_day.png)

## Findings that shaped the modelling
1. Daily laundering counts are fairly steady (322 to 531 a day), but daily transaction volume swings from 207,382 to 1,114,921. The laundering RATE therefore moves mostly because normal volume changes (about 0.04% early, 0.10% late). Precision depends on this base rate, so figures from one period do not transfer automatically to another. A time-based split keeps the test honest about this.
2. 84% of laundering cases use one payment format (ACH), against 11% of all transactions. A model can lean on this simulator property, so we test it with and without that feature.
3. 76% of laundering transactions are the first payment between two accounts, against 24.0% of normal ones (3.2 times as often). Real customers pay new people far more often, so this signal is likely stronger here than in real data.
4. The median time since a sender's previous payment is 60 seconds for laundering and 900 for normal transactions, which motivates the timing and velocity features.
5. The share of normal transactions that are a first payment between two accounts falls from 61% on the first day to 5% on the last day, because payment history builds up. A history-based feature therefore behaves differently early and late in the data, which later periods (such as the test period) will show even more strongly.
6. 14% of transactions are an account paying itself (for example currency conversion or reinvestment), and 0.2% of laundering cases are self-transfers.
7. Only 3,380 of 4,062,781 transactions (0.08%) are positive, so we report precision and recall at fixed alert budgets, not accuracy.
8. Data hygiene: 3 duplicate rows (a negligible share of rows).
