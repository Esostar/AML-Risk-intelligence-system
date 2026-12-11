"""Small FAKE file in PaySim's format, only to check the code runs. Results are meaningless."""
import numpy as np, pandas as pd
rng = np.random.default_rng(3); N = 120_000; STEPS = 240
rows = []
step = np.sort(rng.integers(1, STEPS + 1, N))
types = rng.choice(["PAYMENT", "CASH_IN", "CASH_OUT", "TRANSFER", "DEBIT"], N, p=[.35, .22, .35, .07, .01])
amt = np.round(np.exp(rng.normal(8, 1.3, N)), 2)
orig = np.array([f"C{x}" for x in rng.integers(1, 10**9, N)])
dest = np.array([("M" if t == "PAYMENT" else "C") + str(x) for t, x in zip(types, rng.integers(1, 30000, N))])
ob = np.round(np.exp(rng.normal(9, 1.5, N)), 2); amt = np.minimum(amt, ob * 0.9)
nb = np.round(ob - amt, 2); od = np.round(np.exp(rng.normal(8, 2, N)), 2); nd = np.round(od + amt, 2)
fraud = np.zeros(N, int)
mules = [f"C{x}" for x in range(900000000, 900000150)]
for k in range(250):
    i = rng.integers(0, N - 500); m = mules[k % 150]; victim_bal = ob[i]
    types[i], dest[i], amt[i], nb[i], od[i], nd[i], fraud[i] = "TRANSFER", m, victim_bal, 0.0, 0.0, 0.0, 1
    j = i + int(rng.integers(5, 40)); types[j], orig[j], amt[j], ob[j], nb[j], fraud[j] = "CASH_OUT", m, victim_bal, victim_bal, 0.0, 1
    step[j] = max(step[j], step[i])
df = pd.DataFrame({"step": step, "type": types, "amount": amt, "nameOrig": orig, "oldbalanceOrg": ob,
    "newbalanceOrig": nb, "nameDest": dest, "oldbalanceDest": od, "newbalanceDest": nd, "isFraud": fraud, "isFlaggedFraud": 0})
df.sort_values("step", kind="stable").to_csv("data/raw/synthetic_paysim.csv", index=False)
print(df.shape, df.isFraud.mean())
