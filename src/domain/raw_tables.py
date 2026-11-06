"""Helpers for turning raw (header=None) frames into tables; injected into generated loader code."""
import re

import numpy as np
import pandas as pd

from . import parsing as P


def table(raw, key=None, header_row=0):
    """Use row `header_row` as column names, data below it, blank cells -> NaN, fully-empty rows dropped.
    Tolerates table(df, header_row) / table(raw[key], key, h) as well as table(raw, key, h)."""
    if isinstance(raw, pd.DataFrame):
        df = raw
        if isinstance(key, int):
            header_row = key
    else:
        df = raw[key]
    cols, seen = [], {}
    for j, v in enumerate(df.iloc[header_row].tolist()):
        n = str(v).strip() if not P._isnull(v) else f"col{j}"
        if n in seen:
            seen[n] += 1
            n = f"{n}.{seen[n]}"
        else:
            seen[n] = 0
        cols.append(n)
    out = df.iloc[header_row + 1:].copy()
    out.columns = cols
    for c in out.columns:
        if out[c].dtype == object:
            blank = out[c].map(lambda v: isinstance(v, str) and not v.strip())
            if blank.any():
                out.loc[blank, c] = np.nan
    out = out.dropna(how="all")
    return out.reset_index(drop=True)


def stack(raw, keys, header_row=0):
    """Concatenate table(...) of several sheets/files with the same header, adding '_src' and '_row'."""
    parts = []
    for k in keys:
        t = table(raw, k, header_row)
        t["_src"] = k
        t["_row"] = range(len(t))
        parts.append(t)
    return pd.concat(parts, ignore_index=True)


def sheet_year(key):
    m = re.findall(r"(20\d\d)", str(key))
    return int(m[-1]) if m else None


def sheet_month(key):
    k = str(key).split("::")[-1] if "::" in str(key) else str(key)
    for s in (k, str(key)):
        m = re.search(r"(?:^|[^\d])(\d{1,2})[^\d]{1,3}20\d\d", s)
        if m and 1 <= int(m.group(1)) <= 12:
            return int(m.group(1))
        m = re.search(r"20\d\d[^\d]{1,3}(\d{1,2})(?:[^\d]|$)", s)
        if m and 1 <= int(m.group(1)) <= 12:
            return int(m.group(1))
    return None


def loader_namespace():
    """Globals available to generated loader modules (documented in the loader prompt's HELPERS_DOC)."""
    from .schema import finalize_tables
    ns = dict(pd=pd, np=np, re=re, table=table, stack=stack, sheet_year=sheet_year, sheet_month=sheet_month,
              finalize_tables=finalize_tables)
    for n in ("parse_money", "parse_number", "split_qty_unit", "parse_date", "parse_time", "money_series",
              "number_series", "date_series", "norm_key", "strip_accents", "split_phone", "is_walkin", "parse_imeis", "_isnull"):
        ns[n] = getattr(P, n)
    return ns
