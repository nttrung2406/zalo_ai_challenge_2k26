"""FreeBiz: a business whose records are not a shop's orders / item lines (a spending ledger, grade book, payroll,
boarding house, pawn book, rental slips ...). Its tables are whatever tidy tables the free-form loader built, with a
NOTES text describing them; answer programs work on them directly (plus RAW) with the period and parsing helpers.
"""
import pandas as pd

from .errors import Unanswerable
from .parsing import norm_key
from .periods import Period, _d


class FreeBiz:
    kind = "free"

    def __init__(self, tables, asof, notes="", biz_id=""):
        self.t = {k: v for k, v in (tables or {}).items() if isinstance(v, pd.DataFrame)}
        self.asof = _d(asof)
        self.notes = notes or ""
        self.biz_id = biz_id

    def __getattr__(self, k):
        t = self.__dict__.get("t", {})
        if k in t:
            return t[k]
        raise AttributeError(f"{k!r} is not a table of this business; tables: {sorted(t)}")

    def has(self, table, *cols):
        return table in self.t and all(c in self.t[table].columns for c in cols)

    # ---- period selections (rulebook "Thời gian": periods run to the end of today; later records have not happened) ----
    def upto(self, df, col, x=None):
        """Rows of df whose date column `col` is on or before day x (default: today = B.asof)."""
        x = self.asof if x is None else _d(x)
        d = pd.to_datetime(df[col], errors="coerce").dt.normalize()
        return df[d <= x]

    def between(self, df, col, p, check=True):
        """Rows of df whose date column `col` lies in period p (inclusive), never after today. With check=True a
        period lying entirely outside the column's dates raises Unanswerable (rulebook "Không trả lời được")."""
        d = pd.to_datetime(df[col], errors="coerce").dt.normalize()
        start, end = p.start, min(p.end, self.asof)
        if check and d.notna().any() and (start > d.max() or end < d.min()):
            raise Unanswerable(f"kỳ {p} nằm ngoài khoảng dữ liệu {d.min().date()}..{d.max().date()}")
        return df[(d >= start) & (d <= end)]

    def date_range(self, df, col):
        d = pd.to_datetime(df[col], errors="coerce").dropna()
        return (d.min(), d.max()) if len(d) else (None, None)

    # ---- entity lookup with an explicit premise check (rulebook "Không trả lời được") ----
    def find(self, df, col, text, exact_words=True):
        """Rows of df whose column `col` matches `text` accent/case-insensitively (every word of text, as whole words
        when exact_words). Empty frame when nothing matches: decide then whether the premise is false."""
        key = norm_key(text)
        if not key:
            return df.iloc[0:0]
        k = df[col].map(norm_key)
        if exact_words:
            words = key.split()
            mask = k.map(lambda s: all(f" {w} " in f" {s} " for w in words))
        else:
            mask = k.str.contains(key, regex=False)
        return df[mask]

    def require(self, df, what):
        """Raise Unanswerable('PREMISE: ...') when df is empty: the thing the question takes for granted is absent."""
        if df is None or len(df) == 0:
            raise Unanswerable(f"PREMISE: {what} không có trong dữ liệu")
        return df

    def __repr__(self):
        return f"FreeBiz({self.biz_id}, tables={ {k: len(v) for k, v in self.t.items()} })"


def free_summary(tables, max_chars=12000, max_distinct=15):
    """Compact description of the free-form tables for the answering prompt."""
    out = []
    for name, df in tables.items():
        if not isinstance(df, pd.DataFrame):
            continue
        out.append(f"- B.{name} / B.t[{name!r}]: {len(df)} rows")
        for c in df.columns:
            s = df[c]
            nn = int(s.notna().sum())
            if pd.api.types.is_datetime64_any_dtype(s):
                desc = f"date {s.min()} .. {s.max()}" if nn else "date (all empty)"
            elif pd.api.types.is_bool_dtype(s):
                desc = f"bool True×{int(s.sum())}"
            elif pd.api.types.is_numeric_dtype(s):
                desc = f"num min {s.min():g} max {s.max():g} sum {s.sum():g}" if nn else "num (all empty)"
            else:
                vc = s.dropna().astype(str).value_counts()
                if len(vc) <= max_distinct:
                    desc = "text " + ", ".join(f"{k[:40]!r}×{v}" for k, v in vc.items())
                else:
                    desc = f"text {len(vc)} distinct, e.g. " + ", ".join(repr(x[:40]) for x in vc.index[:6])
            out.append(f"    {c}: {desc}; non-null {nn}")
    text = "\n".join(out)
    return text if len(text) <= max_chars else text[:max_chars] + "\n... (summary truncated)"


def period_of(start, end, label=""):
    return Period(start, end, label)
