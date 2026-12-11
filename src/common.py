"""Shared helpers: save/load with a parquet-first, pickle-fallback strategy."""
from pathlib import Path
import pandas as pd


def save(df: pd.DataFrame, path: str) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(p, index=False)
        return str(p)
    except ImportError:  # pyarrow missing
        alt = p.with_suffix(".pkl")
        df.to_pickle(alt)
        return str(alt)


def load(path: str) -> pd.DataFrame:
    p = Path(path)
    if p.exists():
        return pd.read_parquet(p)
    alt = p.with_suffix(".pkl")
    if alt.exists():
        return pd.read_pickle(alt)
    raise FileNotFoundError(f"Neither {p} nor {alt} exists. Run the previous step first.")
