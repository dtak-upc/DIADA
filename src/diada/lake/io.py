"""Reading a lake: its tables (CSV or Parquet files of one folder, or any {name: path} mapping) and join values."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def table_paths(source, exclude=()) -> dict[str, Path]:
    """{table name: file}, sorted by name. source: a folder of .csv / .parquet files, or a mapping name -> file.
    exclude: table names (or file names) left out."""
    if isinstance(source, dict):
        out = {str(k): Path(v) for k, v in source.items()}
    else:
        files = [p for p in Path(source).iterdir() if p.suffix.lower() in (".csv", ".parquet")]
        out = {p.stem: p for p in files}
    skip = {Path(str(e)).stem for e in exclude}
    return {k: out[k] for k in sorted(out) if k not in skip}


def read_table(path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    for enc in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(path, low_memory=False, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"cannot decode {path}")


def nonempty(df: pd.DataFrame) -> pd.DataFrame:
    """the columns DIADA sees: those with at least one value (the same in every step)"""
    return df.loc[:, df.notna().any()]


def norm(s: pd.Series) -> pd.Series:
    """values as joined: trimmed, upper case, 5.0 = 5 (missing values dropped)"""
    return s.dropna().astype(str).str.strip().str.upper().str.replace(r"\.0$", "", regex=True)


def _codes(s: pd.Series, f):
    """pd.factorize(f(s)) with -1 for missing values, computed on the distinct values only (f is applied elementwise,
    so the codes and their order are the same: each value of f first appears where its first raw value does)"""
    raw, uniq = pd.factorize(s)  # missing values: -1
    if not len(uniq):
        return raw.astype(np.int64), pd.Index([], dtype=object)
    fc, fu = pd.factorize(f(pd.Series(uniq)).to_numpy())
    return np.where(raw >= 0, fc[np.maximum(raw, 0)], -1), pd.Index(fu)


def norm_codes(s: pd.Series):
    """the same as pd.factorize(norm(s)) (codes for the non-missing rows, as one array over all rows with -1 for
    missing) and its labels; fast: norm runs on the distinct values only"""
    return _codes(s, lambda u: u.astype(str).str.strip().str.upper().str.replace(r"\.0$", "", regex=True))


def norm_unique(s: pd.Series) -> np.ndarray:
    """the same values as norm(s).unique(), in the same order"""
    return np.asarray(norm_codes(s)[1], dtype=object)


def str_codes(s: pd.Series):
    """the same as pd.factorize(s.astype(str).where(s.notna())): codes (-1 = missing) and labels, on distinct values"""
    return _codes(s, lambda u: u.astype(str))
