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


# 'Tổng 01/05', 'Tổng cộng', 'Tổng ngày 3:', 'Cộng', 'Total' -- but not a product such as 'Tổng hợp gia vị'
_SUBTOTAL_CELL = re.compile(r"^\s*(tổng(\s+(cộng|ngày|tháng|tuần|kỳ|số|tiền|doanh thu|giá trị|đơn))?\s*([\d/:.\-]|$)"
                            r"|tong cong\b|cộng\b\s*([\d/:.\-]|$)|total\b|subtotal\b|sum\b)", re.I)


def summary_row_mask(df, header_row=0):
    """Rows below the header that are subtotal / summary lines ('Tổng 01/05', 'Cộng', 'Total' in one of the first two
    filled cells) or a repeated header row. Boolean Series aligned with df (rows at or above the header are False)."""
    mask = pd.Series(False, index=df.index)
    body = df.iloc[header_row + 1:]
    if not len(body) or not df.shape[1]:
        return mask
    # first two non-empty text cells of every row (numpy: no per-row Python loop)
    sub = body.iloc[:, :min(6, body.shape[1])].to_numpy(dtype=object)
    txt = np.vectorize(lambda v: v.strip() if isinstance(v, str) and v.strip() else None, otypes=[object])(sub)
    nn = txt != None  # noqa: E711  (elementwise)
    rows = np.arange(len(txt))
    i1 = nn.argmax(axis=1)
    nn2 = nn.copy()
    nn2[rows, i1] = False
    i2 = nn2.argmax(axis=1)
    first = pd.Series(np.where(nn.any(axis=1), txt[rows, i1], ""), dtype=object).fillna("").astype(str)
    second = pd.Series(np.where(nn2.any(axis=1), txt[rows, i2], ""), dtype=object).fillna("").astype(str)
    hit = (first.str.match(_SUBTOTAL_CELL) | second.str.match(_SUBTOTAL_CELL)).to_numpy()
    head = [str(v).strip() if isinstance(v, str) else None for v in df.iloc[header_row].tolist()]
    if sum(h is not None for h in head[:2]) == 2:
        rep = (body.iloc[:, 0].astype(str).str.strip() == head[0]) & (body.iloc[:, 1].astype(str).str.strip() == head[1])
        hit = hit | rep.to_numpy()
    mask.loc[body.index] = hit
    return mask


class AdaptedRaw(dict):
    """Raw tables after apply_column_map: reading a table also reads its source table in the original raw, so a
    read-tracking raw (unused-file check) still sees which source files the loader used."""

    def __init__(self, data, source, src_of):
        super().__init__(data)
        self._source, self._src_of = source, src_of

    def _touch(self, k):
        s = self._src_of.get(k)
        if s is not None:
            try:
                self._source[s]
            except KeyError:
                pass

    def __getitem__(self, k):
        self._touch(k)
        return super().__getitem__(k)

    def get(self, k, default=None):
        self._touch(k)
        return super().get(k, default)


def apply_column_map(raw, spec):
    """Rename a new business's raw tables so a loader written for a sibling business of the same export template
    reads them unchanged (spec built by application/column_align.py):
      spec = {"tables": {new_key: {"key": target_key, "header_row": h, "target_row": t, "rename": {col_idx: name},
                                   "add": [names of empty columns to append],
                                   "values": {col_idx: {raw value: replacement}},
                                   "drop_summary_rows": bool}}}
    Header-row tables: the header cells at row h are renamed and the rows above are cut / padded so the header lands
    at row t. SQLite-like tables (header_row None): columns renamed. Tables not in spec pass through unchanged."""
    out, src_of = {}, {}
    for k in dict.keys(raw):
        df = dict.__getitem__(raw, k)
        m = (spec or {}).get("tables", {}).get(k)
        if not m:
            out[k], src_of[k] = df, k
            continue
        df = df.copy()
        ren = {int(i): n for i, n in (m.get("rename") or {}).items()}
        vmap = {int(i): d for i, d in (m.get("values") or {}).items()}
        add = list(m.get("add") or [])  # columns the loader expects but this business does not have: empty
        if m.get("drop_summary_rows") and m.get("header_row") is not None:
            df = df[~summary_row_mask(df, int(m["header_row"]))].reset_index(drop=True)
        start = 0 if m.get("header_row") is None else int(m["header_row"]) + 1
        for j, d in vmap.items():  # same-meaning value of the template the loader was written for
            if j < df.shape[1]:
                c = df.columns[j]
                body = df[c].iloc[start:]
                df[c] = df[c].astype(object)
                df.loc[df.index[start:], c] = body.map(lambda v: d.get(str(v).strip(), v) if isinstance(v, str) else v)
        if m.get("header_row") is None:
            df.columns = [ren.get(j, c) for j, c in enumerate(df.columns)]
            for n in add:
                df[n] = np.nan
        else:
            h, t = int(m["header_row"]), int(m.get("target_row") or 0)
            for j, n in ren.items():
                if j < df.shape[1]:
                    if df[df.columns[j]].dtype != object:
                        df[df.columns[j]] = df[df.columns[j]].astype(object)
                    df.iat[h, j] = n
            for n in add:
                col = df.shape[1]
                df[col] = pd.Series([np.nan] * len(df), index=df.index, dtype=object)
                df.iat[h, col] = n
            df.columns = range(df.shape[1])
            if h > t:
                df = df.iloc[h - t:].reset_index(drop=True)
            elif h < t:
                pad = pd.DataFrame([[np.nan] * df.shape[1]] * (t - h), columns=df.columns)
                df = pd.concat([pad, df], ignore_index=True)
        nk = m.get("key") or k
        while nk in out:  # two source tables mapped to one name: keep both
            nk = nk + "_"
        out[nk], src_of[nk] = df, k
    return AdaptedRaw(out, raw, src_of)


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
              finalize_tables=finalize_tables, apply_column_map=apply_column_map,
              summary_row_mask=summary_row_mask)
    for n in ("parse_money", "parse_number", "split_qty_unit", "parse_date", "parse_time", "money_series",
              "number_series", "date_series", "norm_key", "strip_accents", "split_phone", "is_walkin", "parse_imeis", "_isnull"):
        ns[n] = getattr(P, n)
    from .periods import lunar_to_solar, parse_lunar
    ns.update(parse_lunar=parse_lunar, lunar_to_solar=lunar_to_solar)
    return ns
