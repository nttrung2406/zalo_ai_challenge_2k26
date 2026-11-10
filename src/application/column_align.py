"""Align a new business's raw tables to those of a library (train) business of the same export template.

Same-template businesses differ by synonym column names in shuffled order ('Ma don' / 'Số CT' / 'Mã bill'), a
varying subset of optional columns, the header row position and the file names. A loader written for one of them
therefore fails on the others with KeyError. This module builds a rename spec (domain.raw_tables.apply_column_map)
that makes the new raw look like the library business's raw, so its loader runs unchanged:

  tables  each new table is paired with the library table whose columns it matches best (file stem as tie-break);
  columns new -> library column by name (generic Vietnamese point-of-sale vocabulary, character trigrams) AND data
          profile (date / number with magnitude / id-like / text, uniqueness): one-to-one, best scores first.

Nothing here is specific to a business: the vocabulary is generic and the spec is validated by the same
deterministic checks as any library loader (application/loader_library.py).
"""
import math
import re

import pandas as pd

from ..domain.parsing import _isnull, norm_key, parse_date, parse_money
from ..domain.raw_tables import summary_row_mask
from .profiling import detect_header, header_names

# role -> regex on the accent-free normalized header (norm_key). Generic POS vocabulary only.
_ROLES = {
    "order_id": r"\b(ma (don|hoa don|hd|bill|chung tu|ct|phieu|giao dich|gd)|so (ct|hd|hoa don|phieu|chung tu|don|bill)"
                r"|ma don hang|order|invoice|hoa don|bill|chung tu)\b",
    "line_no": r"^(stt|tt|no|no\.|#)$|\b(thu tu|tt dong|dong so|line)\b",
    "date": r"\b(ngay|date|thoi gian|thoi diem|time|ngayban|ngay thu)\b",
    "customer": r"\b(khach|kh|ben mua|doi tac|nguoi mua|customer|ma the|client)\b",
    "product_code": r"\b(ma (hang|hh|sp|san pham|h ?hoa|vach)|sku|barcode|ean|id sp|ma hang ban)\b",
    "product_name": r"\b(ten (hang|sp|san pham|thuoc)|san pham|hang hoa|noi dung|mat hang|ten hang|product|item)\b",
    "qty": r"^(sl|s ?\.? ?l|so luong|soluong|qty|so luong ban)$",
    "qty_base": r"\b(quy (doi|ra)|dv le|don vi co ban)\b",
    "unit": r"\b(dvt|don vi|dv tinh|unit)\b",
    "unit_price": r"\b(don gia|gia ban|gia 1 dv|gia don vi|gia hien tai|gia|price)\b",
    "amount": r"\b(thanh tien|t ?\.? ?tien|tien ban|cong|tong bill|tong tien|tongtien|tien hang|gia tri hang|phai thu"
              r"|amount|total)\b",
    "discount": r"\b(giam gia|ck|chiet khau|tien giam|bot|discount)\b",
    "paid": r"\b(khach tra|da tra|da thu|thanh toan|so tien|paid)\b",
    "debt": r"\b(con lai|con no|no|du no|chua tra|debt)\b",
    "status": r"\b(trang thai|tinh trang|xu ly|status|ket qua)\b",
    "pay_method": r"\b(phuong thuc|pttt|hinh thuc thanh toan|loai tt|payment)\b",
    "channel": r"\b(kenh|ban qua|channel)\b",
    "note": r"\b(ghi chu|note|mo ta)\b",
    "phone": r"\b(phone|sdt|so dien thoai|dien thoai)\b",
    "group": r"\b(nhom|loai hang|danh muc|category)\b",
    "brand": r"\b(thuong hieu|hang sx|brand)\b",
    "stock": r"\b(ton|ton kho|stock)\b",
    "cost": r"\b(gia von|gia nhap|cost)\b",
}
_ROLE_RE = {r: re.compile(p) for r, p in _ROLES.items()}
_SAMPLE = 3000


def roles(name):
    k = norm_key(name).replace("_", " ")
    return {r for r, rx in _ROLE_RE.items() if rx.search(k)}


def _trigrams(s):
    s = f"  {norm_key(s).replace('_', ' ')} "
    return {s[i:i + 3] for i in range(len(s) - 2)}


def name_similarity(a, b):
    if norm_key(a) == norm_key(b):
        return 1.0
    ra, rb = roles(a), roles(b)
    tri = _trigrams(a), _trigrams(b)
    j = len(tri[0] & tri[1]) / max(1, len(tri[0] | tri[1]))
    if ra & rb:
        return max(0.75 * len(ra & rb) / len(ra | rb) + 0.25, j)
    return 0.6 * j


def column_profile(values):
    vals = [v for v in values if not _isnull(v) and not (isinstance(v, str) and not v.strip())]
    n = len(values)
    if not vals:
        return {"kind": "empty", "null": 1.0, "uniq": 0.0, "mag": 0.0}
    s = vals[:_SAMPLE]
    uniq = len(set(map(str, s))) / len(s)
    nums = [parse_money(v) for v in s]
    nums = [x for x in nums if x is not None and not (isinstance(x, float) and math.isnan(x))]
    dateish = [v for v in s if not isinstance(v, (int, float)) or 20000 < float(v) < 80000]
    dates = sum(not pd.isna(parse_date(v, 2025)) for v in dateish[:300]) / max(1, min(len(dateish), 300))
    if dateish and dates > 0.8 and len(dateish) > 0.8 * len(s):
        kind = "date"
    elif len(nums) > 0.9 * len(s):
        kind = "number"
    elif sum(bool(re.search(r"\d", str(v))) and bool(re.search(r"[A-Za-z]", str(v))) for v in s) > 0.8 * len(s):
        kind = "id"
    else:
        kind = "text"
    med = sorted(abs(x) for x in nums)[len(nums) // 2] if nums else 0.0
    out = {"kind": kind, "null": round(1 - len(vals) / max(1, n), 3), "uniq": round(uniq, 3),
           "mag": round(math.log10(med + 1), 2) if kind == "number" else 0.0}
    if kind == "text":
        distinct = sorted({str(v).strip() for v in vals})
        if len(distinct) <= 40:  # status / method / channel-like: keep the vocabulary for value mapping
            out["values"] = distinct
    return out


# meaning classes of status words (accent-free), most specific first
STATUS_CLASSES = [
    ("cancelled", re.compile(r"\b(huy|cancel|bo don|khong lay|that bai)")),
    ("returned", re.compile(r"\b(tra (hang|lai)|hoan (hang|tra|tien)|doi tra|return)")),
    ("delivering", re.compile(r"\b(dang (giao|van chuyen|ship|xu ly)|cho (giao|lay|xu ly)|shipping|pending|processing)")),
    ("completed", re.compile(r"\b(hoan thanh|hoan tat|xong|da giao|giao thanh cong|thanh cong|complete|done|da thanh toan)")),
]


def status_class(v):
    k = norm_key(v).replace("_", " ")
    return next((c for c, rx in STATUS_CLASSES if rx.search(k)), None)


def value_map(new_values, lib_values):
    """new raw value -> library raw value with the same meaning, so the borrowed loader's own value mapping applies.
    Exact (normalized) matches first, then status meaning classes; values without a counterpart stay unchanged."""
    lib_norm = {norm_key(v): v for v in lib_values}
    by_class = {}
    for v in lib_values:
        c = status_class(v)
        if c and c not in by_class:
            by_class[c] = v
    out = {}
    for v in new_values:
        if norm_key(v) in lib_norm:
            if lib_norm[norm_key(v)] != v:
                out[v] = lib_norm[norm_key(v)]
            continue
        c = status_class(v)
        if c and c in by_class:
            out[v] = by_class[c]
    return out


def profile_similarity(p, q):
    if p["kind"] == "empty" or q["kind"] == "empty":
        return 0.3 if p["kind"] == q["kind"] else 0.1
    if p["kind"] != q["kind"]:
        # ids are sometimes all-digit codes on one side
        return 0.4 if {p["kind"], q["kind"]} <= {"id", "number", "text"} and "number" not in (p["kind"], q["kind"]) \
            else 0.0
    s = 1.0 - 0.5 * abs(p["uniq"] - q["uniq"]) - 0.3 * abs(p["null"] - q["null"])
    if p["kind"] == "number":
        s -= min(0.6, abs(p["mag"] - q["mag"]) / 4)
    return max(0.0, s)


def table_profile(key, df):
    """{"header_row": h | None (SQLite-like), "summary_rows": n, "columns": [{"name", "kind", "null", "uniq", "mag",
    "values"?}]}"""
    if ".sqlite::" in key or ".db::" in key:
        cols = [(str(c), df[c].tolist()) for c in df.columns]
        h = None
    else:
        h = detect_header(df) if len(df) else 0
        names = header_names(df, h) if len(df) else []
        body = df.iloc[h + 1:h + 1 + _SAMPLE]
        cols = [(names[j], body.iloc[:, j].tolist()) for j in range(min(len(names), body.shape[1]))]
    summary = int(summary_row_mask(df, h).sum()) if h is not None and len(df) else 0
    return {"header_row": h, "summary_rows": summary, "columns": [{"name": n, **column_profile(v)} for n, v in cols]}


def raw_profiles(raw):
    return {k: table_profile(k, dict.__getitem__(raw, k)) for k in dict.keys(raw)}


def _file(key):
    return key.split("::")[0]


def _stem(key):
    f = re.sub(r"\.(xlsx|xls|csv|sqlite|db)$", "", _file(key), flags=re.I)
    return re.sub(r"[\d_\s]+", " ", norm_key(f)).strip()


def match_columns(new_cols, lib_cols, min_score=0.5):
    """[(new_idx, lib_idx, score)] one-to-one, greedy on name x profile score."""
    pairs = []
    for i, a in enumerate(new_cols):
        for j, b in enumerate(lib_cols):
            prof = profile_similarity(a, b)
            if norm_key(a["name"]) == norm_key(b["name"]):  # identical header: it is the same column
                pairs.append((1.0 + 0.1 * prof, i, j))
                continue
            name = name_similarity(a["name"], b["name"])
            if prof <= 0:
                if name < 0.75:
                    continue
                prof = 0.2  # same role, different format (e.g. '1 cái' text vs plain numbers)
            sc = 0.55 * name + 0.45 * prof
            if sc >= min_score:
                pairs.append((sc, i, j))
    used_i, used_j, out = set(), set(), []
    for sc, i, j in sorted(pairs, reverse=True):
        if i not in used_i and j not in used_j:
            used_i.add(i)
            used_j.add(j)
            out.append((i, j, sc))
    return out


def table_match_score(new_t, lib_t):
    if (new_t["header_row"] is None) != (lib_t["header_row"] is None):
        return 0.0, []
    m = match_columns(new_t["columns"], lib_t["columns"])
    n = max(len(lib_t["columns"]), 1)
    return sum(min(sc, 1.0) for _, _, sc in m) / n, m


def build_spec(new_profiles, lib_profiles, min_table=0.35):
    """Rename spec for apply_column_map, or (None, 0) when the layouts do not correspond.

    Returns (spec, coverage): coverage = geometric mean of the share of NEW files and of LIBRARY files that found a
    counterpart, so a one-file library business cannot "cover" a seven-file business by absorbing every table."""
    best = {}
    for nk, nt in new_profiles.items():
        cand = None
        for lk, lt in lib_profiles.items():
            sc, m = table_match_score(nt, lt)
            sc += 0.15 * (_stem(nk) == _stem(lk))
            if cand is None or sc > cand[0]:
                cand = (sc, lk, m)
        if cand is not None and cand[0] >= min_table:
            best[nk] = cand
    # file level: one library file per new file (the majority target), and one new file per library file unless
    # both share the stem (monthly files of one ledger)
    by_file = {}
    for nk, (sc, lk, _) in best.items():
        by_file.setdefault(_file(nk), []).append((sc, _file(lk)))
    target = {}
    for nf, lst in by_file.items():
        votes = {}
        for sc, lf in lst:
            votes[lf] = votes.get(lf, 0) + sc
        lf = max(votes, key=votes.get)
        target[nf] = (votes[lf] / len(lst), lf)
    owner = {}
    for nf, (sc, lf) in sorted(target.items(), key=lambda x: -x[1][0]):
        o = owner.get(lf)
        if o is None or _stem(o + "::") == _stem(nf + "::"):
            owner.setdefault(lf, nf)
        else:
            target[nf] = None  # a different file already took this library file
    tables = {}
    for nk, (sc, lk, m) in best.items():
        t = target.get(_file(nk))
        if t is None or _file(lk) != t[1]:
            continue
        nt, lt = new_profiles[nk], lib_profiles[lk]
        rename = {i: lt["columns"][j]["name"] for i, j, _ in m}
        values = {}
        for i, j, _ in m:
            nv, lv = nt["columns"][i].get("values"), lt["columns"][j].get("values")
            if nv and lv:
                vm = value_map(nv, lv)
                if vm:
                    values[str(i)] = vm
        taken = set(rename.values())
        for i, c in enumerate(nt["columns"]):  # unmatched new columns must not shadow a mapped library name
            if i not in rename and c["name"] in taken:
                rename[i] = c["name"] + " (unmapped)"
        have = {c["name"] for i, c in enumerate(nt["columns"]) if i not in rename} | taken
        add = [c["name"] for c in lt["columns"] if c["name"] not in have and not re.fullmatch(r"col\d+", c["name"])]
        key = nk
        if _file(nk) != _file(lk):
            key = _file(lk) + ("::" + nk.split("::", 1)[1] if "::" in nk and "::" in lk else "")
        tables[nk] = {"key": key, "header_row": nt["header_row"], "target_row": lt["header_row"],
                      "rename": {str(i): n for i, n in rename.items()}, "add": add, "values": values,
                      "drop_summary_rows": bool(nt.get("summary_rows")) and not lt.get("summary_rows"),
                      "score": round(sc, 3)}
    if not tables:
        return None, 0.0
    new_files = {_file(k) for k in new_profiles}
    lib_files = {_file(k) for k in lib_profiles}
    cov_new = len({_file(k) for k in tables}) / len(new_files)
    cov_lib = len({_file(best[k][1]) for k in tables}) / len(lib_files)
    return {"tables": tables}, (cov_new * cov_lib) ** 0.5
