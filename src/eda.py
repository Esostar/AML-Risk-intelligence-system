"""EDA STEP - Understand the data BEFORE modelling, without touching the test period.

Reads the cleaned, time-sorted transactions (output of prepare.py), keeps TRAIN + VALIDATION rows only,
and writes: reports/eda_summary.json, reports/eda/*.png and docs/EDA.md.
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import load


def pct(x, d=2):
    return f"{x*100:.{d}f}%"


def main(a):
    df = load(a.inp)
    df = df[df["split"] != "test"].copy()              # the test period is never inspected here
    L = a.label_name
    n, pos = len(df), df["label"] == 1
    out = Path("reports/eda"); out.mkdir(parents=True, exist_ok=True); Path("docs").mkdir(exist_ok=True)
    S = {"analysed_splits": ["train", "val"], "label_name": L}

    # 1. overview and hygiene
    cols = [c for c in df.columns if c not in ("tx_id", "split")]
    S["overview"] = dict(
        rows=int(n), start=str(df.ts.min()), end=str(df.ts.max()),
        accounts=int(pd.concat([df.src_id, df.dst_id]).nunique()), columns=cols,
        missing_values=int(df[cols].isna().sum().sum()),
        duplicate_rows=int(df.duplicated(subset=[c for c in cols if c != "t"]).sum()),
        non_positive_amounts=int((df.amount_paid <= 0).sum()),
        self_transfer_share=float((df.src_id == df.dst_id).mean()),
        self_transfer_share_of_positives=float((df.src_id == df.dst_id)[pos].mean()) if pos.any() else 0.0,
        same_currency_share=float((df.pay_currency == df.recv_currency).mean()),
        cross_bank_share=float((df.from_bank != df.to_bank).mean()))

    # 2. class balance and drift
    day = df.ts.dt.floor("D")
    daily = df.groupby(day).agg(volume=("label", "size"), positives=("label", "sum"))
    daily["rate"] = daily.positives / daily.volume
    S["class_balance"] = dict(
        positives=int(pos.sum()), rate=float(pos.mean()),
        by_split={s: dict(rows=int((df.split == s).sum()), positives=int(df[df.split == s].label.sum()),
                          rate=float(df[df.split == s].label.mean())) for s in ["train", "val"]},
        daily=[dict(day=str(k.date()), volume=int(r.volume), positives=int(r.positives), rate=float(r.rate)) for k, r in daily.iterrows()])
    fig, ax = plt.subplots(figsize=(7, 4)); ax.bar(range(len(daily)), daily.volume, color="#b8c4d6")
    ax.set_ylabel("Transactions per day"); ax2 = ax.twinx(); ax2.plot(range(len(daily)), daily.rate * 100, color="#0b7a75", marker="o")
    ax2.set_ylabel(f"{L} rate (%)"); ax.set_xticks(range(len(daily))); ax.set_xticklabels([str(d.date())[5:] for d in daily.index], rotation=45)
    ax.set_title("Daily volume and positive rate (train + validation)"); fig.tight_layout(); fig.savefig(out / "daily_rate.png", dpi=150); plt.close(fig)

    # 3. mix by payment format / currency
    def mix(col, top=10):
        g = df.groupby(col, observed=True).agg(rows=("label", "size"), positives=("label", "sum"))
        g["share_of_rows"] = g.rows / n; g["positive_rate"] = g.positives / g.rows
        g["share_of_positives"] = g.positives / max(int(pos.sum()), 1)
        return g.sort_values("rows", ascending=False).head(top)
    pf, cur = mix("payment_format"), mix("pay_currency")
    S["by_payment_format"] = {str(k): {c: float(v) for c, v in r.items()} for k, r in pf.iterrows()}
    S["by_currency"] = {str(k): {c: float(v) for c, v in r.items()} for k, r in cur.iterrows()}
    fig, ax = plt.subplots(figsize=(6.5, 4)); p = pf.sort_values("positive_rate")
    ax.barh(p.index.astype(str), p.positive_rate * 100, color="#0b7a75"); ax.set_xscale("symlog", linthresh=0.001)
    ax.set_xlabel(f"{L} rate (%, log scale)"); ax.set_title("Positive rate by payment format"); fig.tight_layout(); fig.savefig(out / "by_format.png", dpi=150); plt.close(fig)

    # 4. amounts
    la = np.log10(df.amount_paid.clip(lower=0.01))
    S["amounts"] = {k: dict(median=float(df.amount_paid[m].median()), p90=float(df.amount_paid[m].quantile(.9)), p99=float(df.amount_paid[m].quantile(.99)))
                    for k, m in {"normal": ~pos, L: pos}.items()}
    fig, ax = plt.subplots(figsize=(6.5, 4)); bins = np.linspace(la.min(), la.quantile(.999), 60)
    ax.hist(la[~pos], bins=bins, density=True, alpha=.6, label="normal", color="#b8c4d6"); ax.hist(la[pos], bins=bins, density=True, alpha=.6, label=L, color="#0b7a75")
    ax.set_xlabel("log10(amount)"); ax.set_ylabel("density"); ax.legend(); ax.set_title("Amount distribution"); fig.tight_layout(); fig.savefig(out / "amounts.png", dpi=150); plt.close(fig)

    # 5. behaviour (computed with past-only logic: first payment between a pair, gap since sender's previous payment)
    new_pair = df.groupby(["src_id", "dst_id"], sort=False).cumcount() == 0
    gap = df.groupby("src_id", sort=False)["t"].diff()
    beh = {}
    for k, m in {"normal": ~pos, L: pos}.items():
        g = gap[m].dropna()
        beh[k] = dict(first_payment_between_pair=float(new_pair[m].mean()), sender_has_no_earlier_payment=float(gap[m].isna().mean()),
                      median_gap_seconds=float(g.median()) if len(g) else None, same_second_gap_share=float((g == 0).mean()) if len(g) else None)
    S["behaviour"] = beh
    nz = lambda v: None if pd.isna(v) else float(v)
    npd = df.assign(new_pair=new_pair).groupby([day, "label"])["new_pair"].mean().unstack()
    S["new_pair_by_day"] = [dict(day=str(k.date()), normal=nz(r.get(0, np.nan)), positive=nz(r.get(1, np.nan))) for k, r in npd.iterrows()]
    fig, ax = plt.subplots(figsize=(6.5, 4)); xs = range(len(npd))
    ax.plot(xs, npd.get(0) * 100, marker="o", color="#8a96ad", label="normal")
    if 1 in npd: ax.plot(xs, npd[1] * 100, marker="o", color="#0b7a75", label=L)
    ax.set_xticks(list(xs)); ax.set_xticklabels([str(d.date())[5:] for d in npd.index], rotation=45)
    ax.set_ylabel("% that are a first payment between the pair"); ax.set_title("Counterparty novelty by day"); ax.legend(); fig.tight_layout(); fig.savefig(out / "new_pair_by_day.png", dpi=150); plt.close(fig)
    top = df.src_id.value_counts()
    S["concentration"] = dict(top10_sender_share=float(top.head(10).sum() / n), positive_accounts=int(pd.concat([df.src_id[pos], df.dst_id[pos]]).nunique()))
    fig, axs = plt.subplots(1, 2, figsize=(9, 4)); keys = ["first_payment_between_pair", "sender_has_no_earlier_payment"]
    w = .35; x = np.arange(len(keys))
    for i, (k, c) in enumerate([("normal", "#b8c4d6"), (L, "#0b7a75")]):
        axs[0].bar(x + i * w, [beh[k][q] * 100 for q in keys], w, label=k, color=c)
    axs[0].set_xticks(x + w / 2); axs[0].set_xticklabels(["first payment\nbetween pair", "sender's first\npayment"]); axs[0].set_ylabel("% of transactions"); axs[0].legend(); axs[0].set_title("Counterparty novelty")
    bins = np.linspace(0, np.log10(max(gap.max(), 10)), 50)
    for k, m, c in [("normal", ~pos, "#b8c4d6"), (L, pos, "#0b7a75")]:
        g = gap[m].dropna(); axs[1].hist(np.log10(g + 1), bins=bins, density=True, alpha=.6, label=k, color=c)
    axs[1].set_xlabel("log10(seconds since sender's previous payment + 1)"); axs[1].set_title("Timing"); axs[1].legend()
    fig.tight_layout(); fig.savefig(out / "behaviour.png", dpi=150); plt.close(fig)

    # 6. data-driven findings (only statements the numbers support)
    F = []
    r1, r2 = daily.rate.iloc[:max(len(daily) // 3, 1)].mean(), daily.rate.iloc[-max(len(daily) // 3, 1):].mean()
    pmin, pmax, vmin, vmax = int(daily.positives.min()), int(daily.positives.max()), int(daily.volume.min()), int(daily.volume.max())
    if vmax / max(vmin, 1) >= 2 and pmax / max(pmin, 1) < 2:
        F.append(f"Daily {L} counts are fairly steady ({pmin:,} to {pmax:,} a day), but daily transaction volume swings from {vmin:,} to {vmax:,}. "
                 f"The {L} RATE therefore moves mostly because normal volume changes (about {pct(r1)} early, {pct(r2)} late). "
                 f"Precision depends on this base rate, so figures from one period do not transfer automatically to another. A time-based split keeps the test honest about this.")
    elif r1 > 0 and (r2 / r1 >= 1.3 or r2 / r1 <= 0.77):
        F.append(f"The {L} rate moves over time: about {pct(r1)} in the first third of the period against {pct(r2)} in the last third. "
                 f"A random split would hide this drift, so the project uses a time-based split.")
    else:
        F.append(f"The {L} rate is fairly stable over time (about {pct(r1)} early, {pct(r2)} late). A time-based split is still used because production scores future data.")
    top_f = pf.sort_values("share_of_positives", ascending=False).iloc[0]
    top_name = pf.sort_values("share_of_positives", ascending=False).index[0]
    txt = f"{pct(top_f.share_of_positives, 0)} of {L} cases use one payment format ({top_name}), against {pct(top_f.share_of_rows, 0)} of all transactions."
    if top_f.share_of_positives >= 0.6 and top_f.share_of_positives >= 2 * top_f.share_of_rows:
        txt += " A model can lean on this simulator property, so we test it with and without that feature."
    F.append(txt)
    ratio = beh[L]["first_payment_between_pair"] / max(beh["normal"]["first_payment_between_pair"], 1e-9)
    txt = (f"{pct(beh[L]['first_payment_between_pair'], 0)} of {L} transactions are the first payment between two accounts, against "
           f"{pct(beh['normal']['first_payment_between_pair'], 1)} of normal ones ({ratio:.1f} times as often).")
    if ratio >= 3:
        txt += " Real customers pay new people far more often, so this signal is likely stronger here than in real data."
    F.append(txt)
    if beh[L]["median_gap_seconds"] is not None and beh["normal"]["median_gap_seconds"] is not None:
        F.append(f"The median time since a sender's previous payment is {beh[L]['median_gap_seconds']:,.0f} seconds for {L} and "
                 f"{beh['normal']['median_gap_seconds']:,.0f} for normal transactions, which motivates the timing and velocity features.")
    npn = [d["normal"] for d in S["new_pair_by_day"] if d["normal"] is not None]
    if len(npn) >= 3 and npn[0] >= 1.5 * npn[-1]:
        F.append(f"The share of normal transactions that are a first payment between two accounts falls from {pct(npn[0], 0)} on the first day to {pct(npn[-1], 0)} on the last day, "
                 f"because payment history builds up. A history-based feature therefore behaves differently early and late in the data, which later periods (such as the test period) will show even more strongly.")
    if S["overview"]["self_transfer_share"] >= 0.05:
        F.append(f"{pct(S['overview']['self_transfer_share'], 0)} of transactions are an account paying itself (for example currency conversion or reinvestment), "
                 f"and {pct(S['overview']['self_transfer_share_of_positives'], 1)} of {L} cases are self-transfers.")
    F.append(f"Only {int(pos.sum()):,} of {n:,} transactions ({pct(pos.mean())}) are positive, so we report precision and recall at fixed alert budgets, not accuracy.")
    iss = [f"{v:,} {k}" for v, k in [(S["overview"]["missing_values"], "missing values"), (S["overview"]["duplicate_rows"], "duplicate rows"), (S["overview"]["non_positive_amounts"], "non-positive amounts")] if v]
    F.append("Data hygiene: " + (", ".join(iss) + (" (a negligible share of rows)." if sum(int(x.split()[0].replace(",", "")) for x in iss) < 0.001 * n else " need attention.")
                                  if iss else "no missing values, duplicate rows or non-positive amounts were found."))
    S["findings"] = F
    json.dump(S, open("reports/eda_summary.json", "w"), indent=2)

    o, cb = S["overview"], S["class_balance"]
    md = f"""# Exploratory data analysis

Computed on the **training and validation periods only**. The test period was not inspected, so it can still judge the model fairly.
Regenerate with `python src/eda.py`.

## Overview
- {o['rows']:,} transactions, {o['accounts']:,} accounts, {o['start'][:10]} to {o['end'][:10]}
- Missing values: {o['missing_values']:,}; duplicate rows: {o['duplicate_rows']:,}; non-positive amounts: {o['non_positive_amounts']:,}
- Self-transfers: {pct(o['self_transfer_share'])}; same-currency: {pct(o['same_currency_share'], 1)}; cross-bank: {pct(o['cross_bank_share'], 1)}

## Class balance
| Split | Rows | Positives | Rate |
|---|---|---|---|
""" + "\n".join(f"| {k} | {v['rows']:,} | {v['positives']:,} | {pct(v['rate'], 3)} |" for k, v in cb["by_split"].items()) + f"""

![Daily volume and positive rate](../reports/eda/daily_rate.png)

## Mix by payment format
| Format | Share of rows | Positive rate | Share of positives |
|---|---|---|---|
""" + "\n".join(f"| {k} | {pct(v['share_of_rows'], 1)} | {pct(v['positive_rate'], 3)} | {pct(v['share_of_positives'], 1)} |" for k, v in S["by_payment_format"].items()) + f"""

![Positive rate by payment format](../reports/eda/by_format.png)

## Amounts and behaviour
![Amount distribution](../reports/eda/amounts.png)
![Counterparty novelty and timing](../reports/eda/behaviour.png)
![Counterparty novelty by day](../reports/eda/new_pair_by_day.png)

## Findings that shaped the modelling
""" + "\n".join(f"{i+1}. {f}" for i, f in enumerate(F)) + "\n"
    Path(a.out_md).write_text(md, encoding="utf-8")
    print("\n".join(["Findings:"] + [f"- {f}" for f in F])); print(f"\nWrote {a.out_md}, reports/eda_summary.json, reports/eda/*.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--inp", default="data/interim/transactions.parquet")
    p.add_argument("--label-name", dest="label_name", default="laundering")
    p.add_argument("--out-md", dest="out_md", default="docs/EDA.md")
    main(p.parse_args())