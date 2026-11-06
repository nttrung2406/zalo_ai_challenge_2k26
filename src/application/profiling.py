"""Build a compact text profile of a business's raw files for the LLM (header detection, column summaries)."""
import re
from collections import OrderedDict

import pandas as pd

from ..domain.parsing import _isnull, norm_key, parse_date, parse_money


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


# headers whose every distinct value the loader must map explicitly (status / note / category-like columns)
_ENUM_HEADER = re.compile(r"trang thai|tinh trang|status|xu ly|ghi chu|note|loai|kind|type|hinh thuc|phuong thuc|"
                          r"thanh toan|payment|kenh|channel|nhom|group|ly do|reason|\btt\b|ket qua|lam gi|cong viec")


def column_summary(series, max_examples=6, name=""):
    vals = series.tolist()
    nn = [v for v in vals if not _isnull(v)]
    kind = _kind(nn[:2000])
    nun = len(set(map(str, nn)))
    filled = f" ({len(nn)} filled)" if 0 < len(nn) < 0.05 * len(vals) else ""
    out = f"{kind}, null {100 * (1 - len(nn) / max(1, len(vals))):.0f}%{filled}, {nun} distinct"
    max_values = 60 if (kind == "text" and _ENUM_HEADER.search(norm_key(name))) else 15
    if 0 < nun <= max_values:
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


def _header_repeat_mask(data, cols):
    """Rows inside the data that repeat the header (>= 60% of their filled cells equal their column's header)."""
    if len(data) == 0:
        return pd.Series(False, index=data.index)
    hk = [norm_key(c) for c in cols]
    eq = pd.DataFrame({j: data[j].map(lambda v, h=hk[j] if j < len(hk) else "": not _isnull(v) and h != ""
                                        and norm_key(v) == h) for j in data.columns})
    filled = data.notna().sum(axis=1)
    return (eq.sum(axis=1) >= 2) & (eq.sum(axis=1) >= 0.6 * filled)


_CONV = re.compile(r"\d+\s*[^\d\s=|;,]+\s*=\s*\d+|[^\d|]+\|\s*\d+\s*[^\d\s]+")
_PAID = re.compile(r"\b(?:khach tra|da tra|da thanh toan|khach dua|tien tra|tra truoc|paid|da thu|thuc thu)\b")
_ABBR = re.compile(r"\b(?:ghi tat|viet tat|ten goi khac|ten khac|alias|aliases|tu viet tat)\b")
_DEBT_NOTE = re.compile(r"\b(?:no|thieu|ghi so|con lai|chua tra|tra sau)\b")
_RETURN_NOTE = re.compile(r"\b(?:(?<!kiem )tra lai|tra hang|hoan hang|doi tra|mang tra|hoan tra|huy\b|cancel|return|"
                          r"tra ve|khong giao duoc|giao (?:that bai|khong thanh cong|hong)|khong nhan hang|"
                          r"khach (?:khong nhan|bom|tu choi)|bom hang|boom|that bai|failed)")
_NAME_HEADER = re.compile(r"\b(?:ten|khach|nha cung cap|ncc|lai xe|tai xe|nhan vien|nv|hang|hang hoa|mat hang|"
                          r"san pham|tho|mon|nguoi)\b")


def raw_diagnostics(data, cols, keys, hdr):
    """Deterministic '!!' facts about one raw table group that loaders repeatedly got wrong."""
    out = []
    if len(data) == 0:
        return out
    name = lambda j: cols[j] if isinstance(j, int) and j < len(cols) else j  # noqa: E731
    n_hdr = int(hdr.sum())
    if n_hdr:
        out.append(f"  !! {n_hdr} REPEATED HEADER rows inside the data (cells equal the column names): drop them "
                   f"(e.g. rows where the first column == {cols[0]!r}).")
    body = data[~hdr].dropna(how="all")
    # continuation rows: several columns blank on exactly the same rows
    masks = {}
    for j in body.columns:
        m = body[j].isna()
        if 0.05 < m.mean() < 0.95:
            masks.setdefault(m.values.tobytes(), []).append(j)
    first_rows = None
    for js in masks.values():
        if len(js) >= 2:
            m = body[js[0]].isna()
            first_rows = ~m
            out.append(f"  !! columns {[name(j) for j in js]} are blank on the same {int(m.sum())} rows: those are "
                       f"CONTINUATION rows of the record (order) above. Forward-fill only the record key; take "
                       f"record-level fields from the record's first row (groupby(key).transform('first')).")
            group_cols = js
            break
    # exact duplicates, judged inside a record: continuation rows get their record's fields first
    ctx = body.copy()
    if first_rows is not None:
        ctx[group_cols] = ctx[group_cols].ffill()
    strip = ctx.apply(lambda c: c.map(lambda v: v.strip() if isinstance(v, str) else v)).astype(str)
    dup_strip = int(strip.duplicated().sum())
    dup_raw = int(ctx.astype(str).duplicated().sum())
    if dup_strip:
        extra = f" ({dup_strip - dup_raw} of them only after stripping whitespace)" if dup_strip > dup_raw else ""
        out.append(f"  !! {dup_strip} rows are EXACT DUPLICATES of an earlier row of the same record{extra}: export "
                   f"duplicates, drop them (strip whitespace first, then drop_duplicates within the order).")
    for j in body.columns:
        nn = int(body[j].notna().sum())
        if 0 < nn <= 0.1 * len(body) and len(body) >= 50:
            where = ""
            if first_rows is not None and body[j].notna()[~first_rows].sum() == 0:
                where = " and only on records' first rows"
            out.append(f"  !! column {name(j)!r} is filled on only {nn} of {len(body)} rows{where}: it applies to "
                       f"those records only. NEVER forward-fill it down the sheet (that marks every later record).")
    for j in body.columns:
        h = norm_key(name(j))
        sv = body[j].dropna()
        sv = sv[sv.map(lambda v: isinstance(v, str))]
        if len(sv):
            conv = sv[sv.str.contains(_CONV)]
            if len(conv) >= max(1, 0.05 * len(sv)) and not _PAID.search(h):
                ex = conv.drop_duplicates().head(4).tolist()
                chain = any("|" in v for v in ex)
                out.append(f"  !! column {name(j)!r} holds UNIT CONVERSION text, e.g. {ex}." + (
                    " Chained form 'big | n mid' means 1 big = n mid units; multiply through the chain down to the"
                    " BASE unit (e.g. hộp | 15 vỉ with 1 vỉ = 12 viên -> 1 hộp = 180 viên)." if chain else
                    " Parse every pair into a factor to the base unit; sales AND purchases in big units need it."))
            keys_ = sv.map(norm_key)
            if (_ENUM_HEADER.search(h) or sv.nunique() <= 60) and not _NAME_HEADER.search(h):
                ret = keys_[keys_.str.contains(_RETURN_NOTE)]
                if len(ret):
                    out.append(f"  !! column {name(j)!r} has {len(ret)} cells meaning return/cancel: "
                               f"{sorted(set(sv[ret.index]))[:12]}. Map EACH distinct value to a status explicitly "
                               f"('Đã giao' = 'hoàn thành'; 'Đang xử lý' is NOT 'hoàn thành'; a failed delivery such as "
                               f"'Không giao được' / khách không nhận is 'huỷ', never 'đang giao').")
                debt = keys_[keys_.str.contains(_DEBT_NOTE)]
                if len(debt) >= 3 and sv[debt.index].nunique() > 5:
                    out.append(f"  !! column {name(j)!r} records DEBT in free text ({len(debt)} cells), e.g. "
                               f"{sv[debt.index].drop_duplicates().head(5).tolist()}: parse the owed amount "
                               f"('nợ 130k', 'thiếu lại 456.500đ', 'nợ cả đơn' = whole order, 'đủ'/'hết rồi' = 0).")
                warr = keys_[keys_.str.contains(r"\bbao hanh\b")]
                if len(warr) >= 3:
                    out.append(f"  !! column {name(j)!r} mentions 'bảo hành' in {len(warr)} cells: flag those "
                               f"records with is_warranty=True.")
        if "quy doi" in h and re.search(r"\b(?:sl|so luong|qty|luong)\b", h) and _kind(body[j].dropna().tolist()[:2000]) in ("numeric", "numeric-text"):
            out.append(f"  !! column {name(j)!r} is numeric 'quy đổi': it is most likely ALREADY the quantity in base "
                       f"units (qty_base), not a factor. Verify on a few rows against the conversion table.")
        if _PAID.search(h):
            out.append(f"  !! column {name(j)!r} is a paid amount: if a payments / receipts / debt table also exists it "
                       f"is usually CUMULATIVE (sum of all slips), not paid at purchase. Compare it with the payment "
                       f"slips before using it as orders.paid_at_purchase.")
    k = norm_key(" ".join(str(x) for x in keys)) + " " + " ".join(norm_key(c) for c in cols)
    if _ABBR.search(k):
        out.append("  !! this is an ABBREVIATION / alias table: expand every abbreviation in the sales lines to the "
                   "full name (and code / type) before computing anything; unknown spellings -> norm_key match.")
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
            lines.append(f"  [{j}] {c!r}: {column_summary(ser, max_cols_examples, c)}")
        hdr = _header_repeat_mask(data, cols) if not is_sql else pd.Series(False, index=data.index)
        lines.extend(_odd_rows(data[~hdr], cols))
        lines.extend(raw_diagnostics(data, cols, keys, hdr))
        # a few raw rows to show layout (blank-continuation rows etc.)
        sample = (first if is_sql else first.iloc[h + 1:]).head(6)
        lines.append("  first rows: ")
        for _, r in sample.iterrows():
            lines.append("    " + str([None if _isnull(v) else (str(v)[:40] if isinstance(v, str) else v) for v in r.tolist()]))
        lines.append("")
    return "\n".join(lines)
