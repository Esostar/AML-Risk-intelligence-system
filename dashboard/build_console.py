"""Builds dashboard/aml_console.html (self-contained page) from the files in reports/. Run from the project root."""
import json, re, base64, pandas as pd
U="reports/"
m=json.load(open(U+"metrics_v5nopay.json"))["full_model"]
sp=json.load(open(U+"split_summary.json"))
al=pd.read_csv(U+"alert_reasons_v5nopay.csv")
fr=pd.read_csv(U+"reason_frequency_v5nopay.csv").head(10)
pr="data:image/png;base64,"+base64.b64encode(open(U+"pr_curve_test_v5nopay.png","rb").read()).decode()
NAMES={"new_pair":"First payment between the accounts","amt_z_currency":"Amount profile","s_match_inflow_1h":"Similar amount received in last hour",
"s_burst_1h_of_24h":"Burst of sender activity","d_unique_send_prior":"Receiver's number of distinct senders","s_prior_recv_count":"Sender previously received payments",
"s_gap_sec":"Time since sender's last payment","d_recv_24h":"Receiver's payments in last 24 hours","pay_currency":"Payment currency","round_trip_prior":"Money flowed back between the accounts",
"d_prior_sent_count":"Receiver previously sent payments","s_prior_count":"Sender's payment history"}
def nice(t):
    r=re.match(r"^(\w+) = (.+)$",t)
    if not r: return t
    f,v=r.group(1),r.group(2)
    try: n=float(v)
    except: n=None
    P={"d_unique_send_prior":lambda:f"The receiving account has had {int(n)} different sender(s) before",
       "s_burst_1h_of_24h":lambda:f"The sender's recent activity is bursty (ratio of last-hour to last-24-hour payments: {n:.2f})",
       "pay_currency":lambda:f"Payment currency: {v}","recv_currency":lambda:f"Received currency: {v}",
       "s_prior_recv_count":lambda:f"The sender has previously received {int(n)} payment(s), so it can act as a pass-through",
       "d_prior_sent_count":lambda:f"The receiving account has previously sent {int(n)} payment(s)",
       "s_prior_count":lambda:f"The sender has {int(n)} earlier payment(s) on record",
       "d_prior_count":lambda:f"The receiving account has {int(n)} earlier incoming payment(s) on record",
       "s_prior_recv_amt":lambda:"The sender has previously received a large total amount of money",
       "s_unique_recv_prior":lambda:f"The sender has paid {int(n)} different recipient(s) before",
       "log_amount":lambda:"The transaction amount is unusual in this context",
       "amt_vs_s_mean":lambda:f"The amount is {n:.1f} times the sender's usual payment",
       "d_prior_mean":lambda:"The receiving account's typical incoming amount differs from this one",
       "s_flow_ratio":lambda:"Money sent by this account is large compared with what it received before",
       "s_recv_1h":lambda:f"The sender received {int(n)} payment(s) in the last hour","s_recv_24h":lambda:f"The sender received {int(n)} payment(s) in the last 24 hours","s_recv_10m":lambda:f"The sender received {int(n)} payment(s) in the last 10 minutes",
       "d_recv_24h":lambda:f"The receiving account got {int(n)} payment(s) in the last 24 hours"}
    return P[f]() if f in P and (n is not None or f in("pay_currency","recv_currency")) else t
s=al.sample(300,random_state=0).sort_values("score",ascending=False)
alerts=[dict(id=int(r.tx_id),y=int(r.true_label),s=round(r.score,4),p=round(r.calibrated_probability,3),
  r=[nice(r.reason_1),nice(r.reason_2),nice(r.reason_3)],e=[round(r.reason_1_effect,3),round(r.reason_2_effect,3),round(r.reason_3_effect,3)]) for r in s.itertuples()]
keep={k:m[k] for k in["test_pr_auc","test_precision","test_recall","test_alerts_per_day","test_base_rate","budget_table","bootstrap_95ci"]}
freq=[[NAMES.get(r.iloc[0],r.iloc[0]),float(r.iloc[1])] for _,r in fr.iterrows()]
data=json.dumps(dict(metrics=keep,split=sp,alerts=alerts,freq=freq,pr=pr),separators=(",",":")).replace("</","<\\/")
html=open("dashboard/template.html",encoding="utf-8").read().replace("__DATA__",data)
for out in ("dashboard/aml_console.html", "docs/index.html"):
    open(out,"w",encoding="utf-8").write(html)
print(len(html)//1024,"KB;", sum(1 for a in alerts for x in a["r"] if re.match(r"^\w+ = ",x)),"raw-looking reasons left")
