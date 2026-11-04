"""Build a compact text profile of a business's raw files for the LLM (header detection, column summaries)."""
import re
from collections import OrderedDict

import pandas as pd

from ..domain.parsing import _isnull, parse_date, parse_money


def _is_texty(v):
    if _isnull(v):
        return False
    if isinstance(v, str):
        s = v.strip()
        return bool(s) and not re.fullmatch(r"[-+\d.,:/ đk%]+", s)
    return False


def detect_header(df, max_rows=8):
    """Return (header_row_index, header_rows_used). Picks the row with most text-like cells in the first rows."""
    best, best_n = 0, -1
    for i in range(min(max_rows, len(df))):
        n = sum(_is_texty(v) for v in df.iloc[i].tolist())
        if n > best_n:
            best, best_n = i, n
    return best


def header_names(df, h):
    """Column names from header row h; when the row above is a group-label row, prefix is shown separately."""
    names = []
    for j, v in enumerate(df.iloc[h].tolist()):
        names.append(str(v).strip() if not _isnull(v) else f"col{j}")
    return names


def _kind(vals):
    vals = [v for v in vals if not _isnull(v)]
    if not vals:
        return "empty"
    n = len(vals)
    num = sum(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals)
    dates = sum(not pd.isna(parse_date(v, 2025)) for v in vals[:200] if not isinstance(v, (int, float)) or 20000 < v < 80000)
    money = sum(not pd.isna(parse_money(v)) for v in vals[:200])
    sample = min(n, 200)
    if dates / sample > 0.8:
        return "date-like"
    if num / n > 0.95:
        return "numeric"
    if money / sample > 0.9:
        return "numeric-text"
    return "text"


def _fmt(v):
    s = repr(v) if not isinstance(v, str) else repr(v[:60])
    return s


def column_summary(series, max_examples=6):
    vals = series.tolist()
    nn = [v for v in vals if not _isnull(v)]
    kind = _kind(nn[:2000])
    nun = len(set(map(str, nn)))
    out = f"{kind}, null {100 * (1 - len(nn) / max(1, len(vals))):.0f}%, {nun} distinct"
    if 0 < nun <= 15:
        vc = pd.Series(list(map(str, nn))).value_counts()
        out += "; values: " + ", ".join(f"{k!r}×{c}" for k, c in vc.items())
    else:
        # diverse examples: differing python types / formats
        seen, ex = set(), []
        for v in nn:
            sig = (type(v).__name__, re.sub(r"\d", "9", str(v))[:20])
            if sig not in seen:
                seen.add(sig)
                ex.append(_fmt(v))
            if len(ex) >= max_examples:
                break
        out += "; examples: " + ", ".join(ex)
    if kind in ("numeric", "numeric-text"):
        ms = pd.Series([parse_money(v) for v in nn]).dropna()
        if len(ms):
            out += f"; range {ms.min():g}..{ms.max():g}"
    if kind == "date-like":
        ds = pd.Series([parse_date(v, 2025) for v in nn[:50000]]).dropna()
        if len(ds):
            out += f"; range {ds.min()}..{ds.max()}"
    return out


_SUBTOTAL = re.compile(r"^\s*(tổng\s+(ngày|cộng|tháng|tuần|kỳ|số|tiền|doanh)|cộng\b|total\b|subtotal\b|sum\b)", re.I)


def _odd_rows(data, cols, max_examples=4):
    """Report rows that do not look like ordinary data rows: much sparser than usual or subtotal-like text."""
    out = []
    if len(data) == 0:
        return out
    nn = data.notna().sum(axis=1)
    med = nn.median()
    sparse = nn <= max(1, med / 2)
    sub = data.apply(lambda c: c.map(lambda v: isinstance(v, str) and bool(_SUBTOTAL.match(v)))).any(axis=1)
    for name, m in (("SUBTOTAL/SUMMARY-LIKE rows (text like 'Tổng ngày', 'Tổng cộng', 'Cộng')", sub),
                    (f"SPARSE rows (<= {max(1, med / 2):g} filled cells; typical {med:g})", sparse & ~sub)):
        n = int(m.sum())
        if n:
            ex = data[m].head(max_examples)
            out.append(f"  !! {n} {name}; examples:")
            for _, r in ex.iterrows():
                out.append("     " + str({cols[j] if j < len(cols) else j: v for j, v in enumerate(r.tolist()) if not _isnull(v)}))
    return out


def _sig(df, is_sql):
    if is_sql:
        return tuple(df.columns)
    h = detect_header(df)
    return tuple(header_names(df, h))


def profile_tables(raw, max_cols_examples=6):
    """Text profile of a business's raw tables ({key: DataFrame}) for the loader prompt."""
    # group sheets of the same file with identical headers (monthly sheets); also across files with same header
    groups = OrderedDict()
    for key, df in raw.items():
        is_sql = ".sqlite::" in key or ".db::" in key
        groups.setdefault((_sig(df, is_sql), is_sql), []).append(key)
    lines = []
    for (sig, is_sql), keys in groups.items():
        dfs = [raw[k] for k in keys]
        first = dfs[0]
        if is_sql:
            h = None
            data = pd.concat(dfs, ignore_index=True)
            cols = list(first.columns)
        else:
            h = detect_header(first)
            cols = header_names(first, h)
            data = pd.concat([d.iloc[detect_header(d) + 1:] for d in dfs], ignore_index=True)
            data.columns = range(data.shape[1])
        total = len(data)
        if len(keys) == 1:
            lines.append(f"### TABLE {keys[0]!r}  ({total} data rows)")
        else:
            lines.append(f"### TABLE GROUP of {len(keys)} tables with the same header ({total} data rows total): "
                         + ", ".join(repr(k) for k in keys))
        if not is_sql:
            lines.append(f"header row index (0-based, raw header=None frame): {h}")
            if h > 0:
                for r in range(h):
                    row = first.iloc[r].tolist()
                    if any(not _isnull(v) for v in row):
                        lines.append(f"  row {r} above header (group labels / title): {[None if _isnull(v) else v for v in row]}")
        for j, c in enumerate(cols):
            ser = data[c] if is_sql else data[j]
            lines.append(f"  [{j}] {c!r}: {column_summary(ser, max_cols_examples)}")
        lines.extend(_odd_rows(data, cols))
        # a few raw rows to show layout (blank-continuation rows etc.)
        sample = (first if is_sql else first.iloc[h + 1:]).head(6)
        lines.append("  first rows: ")
        for _, r in sample.iterrows():
            lines.append("    " + str([None if _isnull(v) else (str(v)[:40] if isinstance(v, str) else v) for v in r.tolist()]))
        lines.append("")
    return "\n".join(lines)
