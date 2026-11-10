"""Stage A shortcut: reuse a loader written for a similar TRAIN business before asking the LLM to write one.

The businesses are exports of a few recurring templates (same file names / sheet layouts / column headers with noise),
so a loader that already works for one train business often works unchanged for a new business of the same family.

  raw_signature(raw)       tokens of the file stems and of every table's header row
  LoaderMatcher.match()    ranks library loaders by signature similarity, runs the closest ones on the new raw data
                           and accepts the first that passes every deterministic check (runs, schema, no unread data
                           file, data reaching the README's last date, no blocking quality warning). Otherwise it
                           returns the best near miss, which the generator then repairs instead of writing a loader
                           from scratch (much easier for a small model).

The library holds train-split loaders only (built with `python -m src build-library`); see training_code/README.md.
"""
import re
import traceback

import pandas as pd

from ..domain.parsing import norm_key, parse_date
from ..domain.schema import validate
from .column_align import build_spec, raw_profiles, status_class
from .profiling import detect_header, header_names

_STEM_NOISE = re.compile(r"\b(t|thang|th)?\d+\b|_\d+|\d{4}|\bsheet\d*\b")


def _stem(key):
    """'So_chi_tiet_ban_hang_2026.xlsx::T06_2026' -> {'so chi tiet ban hang'} (+ a sheet token when not a month)."""
    file, _, sheet = key.partition("::")
    file = re.sub(r"\.(xlsx|xls|csv|sqlite|db)$", "", file, flags=re.I)
    out = {norm_key(_STEM_NOISE.sub(" ", norm_key(file).replace("_", " "))).strip()}
    s = norm_key(_STEM_NOISE.sub(" ", norm_key(sheet or "").replace("_", " "))).strip()
    if s:
        out.add("sheet:" + s)
    return {t for t in out if t and t != "sheet:"}


def _headers(key, df):
    if ".sqlite::" in key or ".db::" in key:
        names = [str(c) for c in df.columns]
    elif len(df):
        names = header_names(df, detect_header(df))
    else:
        names = []
    return {norm_key(n) for n in names if n and not re.fullmatch(r"col\d+", str(n))}


def raw_signature(raw):
    """{"stems": [...], "headers": [...]} for a business's raw tables ({key: header=None frame})."""
    stems, headers = set(), set()
    for k, df in dict.items(raw):
        stems |= _stem(k)
        headers |= _headers(k, df)
    return {"stems": sorted(stems), "headers": sorted(headers)}


def _jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 0.0


def similarity(sig_a, sig_b):
    """0..1: mostly the column headers (layout), partly the file / sheet names."""
    return 0.7 * _jaccard(sig_a["headers"], sig_b["headers"]) + 0.3 * _jaccard(sig_a["stems"], sig_b["stems"])


_LAST_DAY = re.compile(r"(?:có|co)\s+(?:đến|den)\s+(?:hết\s+|het\s+)?(?:ngày\s+)?(\d{1,2}/\d{1,2}/\d{4})", re.I)


def readme_last_date(readme):
    m = _LAST_DAY.search(readme or "")
    d = parse_date(m.group(1)) if m else None
    return None if d is None or pd.isna(d) else d


_UNPARSED = re.compile(r"has (\d+) unparsed")
# raw status meaning classes -> the canonical status they must become (column_align.STATUS_CLASSES vocabulary)
_CANON_STATUS = {"cancelled": "huỷ", "returned": "trả hàng", "delivering": "đang giao"}
_STATUS_COL = re.compile(r"\b(trang thai|tinh trang|xu ly|status|ket qua)\b")


def status_problems(raw, orders):
    """A borrowed loader maps status VALUES it knows; a sibling business may write them differently and the default
    branch then turns cancelled / returned orders into completed ones, or the reverse. Compare the raw status words
    (meaning classes, column_align.STATUS_CLASSES) with the canonical statuses, both ways."""
    if "status" not in orders.columns:
        return []
    got = orders["status"].astype(str).value_counts()
    per_col = {}  # (column name, meaning class) -> rows, summed over monthly sheets / files with that column
    for key, df in dict.items(raw):
        if df is None or len(df) < 20:
            continue
        if ".sqlite::" in key or ".db::" in key:
            data, names = df, [str(c) for c in df.columns]
        else:
            h = detect_header(df)
            data, names = df.iloc[h + 1:], header_names(df, h)
        for j, name in enumerate(names):
            if j >= data.shape[1] or not _STATUS_COL.search(norm_key(name).replace("_", " ")):
                continue
            cls = data.iloc[:, j].dropna().astype(str).map(status_class).value_counts()
            for c, n in cls.items():
                k = (norm_key(name), c)
                per_col[k] = per_col.get(k, 0) + int(n)
    want = {}  # meaning class -> rows in the best-supplied status column (rows may be line-level: >= orders)
    for (_, c), n in per_col.items():
        want[c] = max(want.get(c, 0), n)
    if not want:
        return []
    out = []
    for c, canon in _CANON_STATUS.items():
        w, have = want.get(c, 0), int(got.get(canon, 0))
        if w >= 5 and have < max(1, 0.05 * w):
            out.append(f"raw status words mean {canon!r} on {w} rows but orders have {have}")
        if have > 1.05 * w + 5:
            out.append(f"orders have {have} {canon!r} but raw status words support at most {w}")
    return out[:3]


def acceptance_problems(tables, raw, readme, unused_files, unrepresented_columns):
    """Deterministic reasons not to trust a borrowed loader's output (empty list = accept). Calibrated on loaders
    that worked: a few unparsed values, invoice-only data without line items and raw columns of unknown use are
    tolerated (the businesses' own loaders show them too); unreadable files, wrong date coverage and missing
    amounts are not."""
    orders, lines = tables.get("orders"), tables.get("lines")
    n_orders = len(orders) if isinstance(orders, pd.DataFrame) else 0
    probs = []
    for p in validate(tables):
        m = _UNPARSED.search(p)
        if m and int(m.group(1)) <= max(5, 0.001 * max(n_orders, 1)):
            continue
        probs.append(p)
    if probs:
        return probs
    if not n_orders:
        return ["no orders"]
    unused = unused_files(raw)
    if unused:
        probs.append(f"data files never read: {unused}")
    last = readme_last_date(readme)
    dates = pd.to_datetime(orders["order_date"], errors="coerce")
    if last is not None:
        mx = dates.max()
        if pd.isna(mx) or mx < last - pd.Timedelta(days=31):
            probs.append(f"orders end {mx}, README says data runs to {last.date()}")
    if dates.isna().mean() > 0.01:
        probs.append(f"{dates.isna().mean():.0%} of order dates unparsed")
    probs += status_problems(raw, orders)
    if isinstance(lines, pd.DataFrame) and len(lines):
        amt = pd.to_numeric(lines["amount"], errors="coerce") if "amount" in lines.columns else None
        if amt is None or amt.isna().mean() > 0.05 or float(amt.fillna(0).sum()) <= 0:
            probs.append("line amounts missing or zero")
    else:  # invoice-level data: the order totals must carry the money
        tot = [c for c in ("goods_total", "total_payable") if c in orders.columns]
        if not tot or float(pd.to_numeric(orders[tot[0]], errors="coerce").fillna(0).sum()) <= 0:
            probs.append("no lines and no order totals")
    return probs


COLUMN_MAP_MARK = "# --- column map (pipeline): this business's raw columns renamed for a sibling template's loader ---"


def with_column_map(code, spec):
    """Library loader + a wrapper that first renames the new raw tables (domain.raw_tables.apply_column_map)."""
    return (code.rstrip() + "\n\n\n" + COLUMN_MAP_MARK + "\n_DM_COLUMN_MAP = " + repr(spec) +
            "\n_dm_library_load = load\n\n\ndef load(raw):\n"
            "    return _dm_library_load(apply_column_map(raw, _DM_COLUMN_MAP))\n")


class LoaderMatcher:
    def __init__(self, library, runner, log=print, top_k=3, min_similarity=0.35, prepare=lambda code: code):
        self.library = library  # LoaderLibrary port: entries() -> [{"name", "code", "signature"}]
        self.runner = runner
        self.prepare = prepare  # e.g. append the pipeline's deterministic finalizer
        self.log = log
        self.top_k = top_k
        self.min_similarity = min_similarity

    def ranked(self, raw, exclude=None, profiles=None):
        """[(score, entry, column-map spec | None)] best first. Score mixes name/header similarity with how well the
        raw tables' columns align by data profile (headers are renamed between same-template businesses)."""
        sig = raw_signature(raw)
        profiles = profiles if profiles is not None else raw_profiles(raw)
        scored = []
        for e in self.library.entries():
            if e["name"] == exclude:
                continue
            sim, spec = similarity(sig, e["signature"]), None
            lib_tables = e["signature"].get("tables")
            if lib_tables:
                spec, coverage = build_spec(profiles, lib_tables)
                if spec:
                    mean = sum(t["score"] for t in spec["tables"].values()) / len(spec["tables"])
                    sim = max(sim, 0.3 * sim + 0.7 * min(1.0, mean) * coverage)
            scored.append((sim, e, spec))
        return sorted([x for x in scored if x[0] >= self.min_similarity], key=lambda x: -x[0])

    def _try(self, code, raw, readme, unused_files, unrepresented_columns, tracking):
        rw = tracking(raw) if tracking else raw
        try:
            tables, _ = self.runner.run(self.prepare(code), rw)
            return acceptance_problems(tables, rw, readme, unused_files, unrepresented_columns)
        except Exception:  # noqa: BLE001
            return ["error: " + traceback.format_exc().strip().splitlines()[-1][:200]]

    def match(self, biz_id, raw, readme, unused_files, unrepresented_columns, tracking=None):
        """-> (accepted_code | None, near_miss_code | None, report lines). `tracking` wraps raw to record reads."""
        report, near, first = [], None, None
        for sim, e, spec in self.ranked(raw, exclude=biz_id)[:self.top_k]:
            tries = [("as is", e["code"])] + ([("column map", with_column_map(e["code"], spec))] if spec else [])
            for how, code in tries:
                probs = self._try(code, raw, readme, unused_files, unrepresented_columns, tracking)
                report.append(f"library {e['name']} sim={sim:.2f} {how}: " +
                              ("ACCEPT" if not probs else "; ".join(probs)[:300]))
                self.log(f"[{biz_id}] {report[-1]}")
                if not probs:
                    return code, None, report
                if near is None and not any(p.startswith("error") for p in probs):
                    near = code  # runs: the best starting point for a repair
                if first is None and sim >= 0.5:
                    first = code
        if near is None:
            near = first  # nothing runs, but a close template still beats writing a loader from scratch
        return None, near, report
