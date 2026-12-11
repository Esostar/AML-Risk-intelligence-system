# Replication on a second dataset

**Question:** do the results hold on a different simulated world? We reran the identical pipeline (same
features, same settings, nothing re-tuned) on IBM AMLworld **LI-Small**, which has about half the laundering rate of HI-Small.

| Setting | Test PR-AUC (95% interval) | PR-AUC vs random | ROC-AUC | Precision | Recall | Alerts/day |
|---|---|---|---|---|---|---|
| HI-Small, trained and tested on HI (headline) | 0.652 (0.635 to 0.673) | 369x | 0.979 | 0.81 | 0.55 | 123 |
| LI-Small, retrained on LI with identical settings | 0.212 (0.184 to 0.245) | 318x | 0.941 | 0.56 | 0.16 | 30 |
| LI-Small, scored by the HI-trained model (no retraining) | 0.271 (0.243 to 0.308) | 405x | 0.945 | 0.40 | 0.26 | 66 |

Precision and recall are at the threshold chosen on the validation period of the model's own training data
(the transfer row uses the original HI threshold). Test base rates: HI 0.177%, LI 0.067%.

| Fixed alert budget (precision / recall) | top 0.1% of transactions | top 0.5% | top 1% |
|---|---|---|---|
| HI, trained on HI | 0.90 / 0.51 | 0.26 / 0.74 | 0.14 / 0.79 |
| LI, trained on LI | 0.18 / 0.27 | 0.06 / 0.44 | 0.04 / 0.52 |
| LI, scored by HI model | 0.22 / 0.33 | 0.07 / 0.52 | 0.04 / 0.58 |

## What we conclude
- **The method works on both datasets,** about 320 to 405 times better than random, and the no-future-leak test passes on both.
- **Absolute performance is much lower on LI.** Laundering is rarer and the model finds about half as many cases at the same alert volume.
- **Transfer holds up.** The HI-trained model, with no retraining, scored slightly higher on LI than a model trained on LI itself
  (0.271 vs 0.212; the intervals nearly touch, so treat it as roughly equal). A likely reason is that LI has fewer laundering cases to learn from (1,813 vs 2,299 in training).
- **Account-level detection is much weaker on LI** for the retrained model: 15.8% of laundering accounts alerted, 51.9% of alerted accounts correct (HI: 51.3% and 72.3%).
- **More of LI's laundering is invisible to this model.** About 22% of LI laundering transactions use non-ACH formats (cheque, card, cash, Bitcoin), against about 8% in HI, and the model catches almost none of them.

## What this does not show
- Both datasets come from the **same simulator**. This tests robustness to a changed laundering rate, not performance on real data.
- Settings were frozen, not tuned for LI. A tuned LI model might score higher.
- LI's test period holds only 925 laundering cases, so intervals are wider and are optimistic because accounts are correlated.
