"""Proves features are point-in-time: truncating the future must not change past features."""
import sys; sys.path.insert(0, "src")
import numpy as np
from common import load
from features import build

N = int(sys.argv[1]) if len(sys.argv) > 1 else None   # e.g. 1000000 for a fast real-data check
PATH = sys.argv[2] if len(sys.argv) > 2 else "data/interim/transactions.parquet"
df = load(PATH)
if N: df = df.iloc[:N].reset_index(drop=True)
full = build(df)
cut = len(df) // 2
part = build(df.iloc[:cut].reset_index(drop=True))
for c in full.columns:
    a, b = full[c].iloc[:cut].reset_index(drop=True), part[c]
    if str(a.dtype) == "category":
        ok = (a.astype(str).values == b.astype(str).values).all()
    else:
        ok = np.allclose(a.astype(float), b.astype(float), equal_nan=True)
    assert ok, f"FUTURE LEAK in feature {c}"
print("PASS: no feature changes when future rows are removed.")
