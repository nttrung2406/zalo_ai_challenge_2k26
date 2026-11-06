"""Independent loader audit (generator + verifier pattern).

An auditor LLM call sees only the README, the raw profile and the rulebook (never the loader code). It writes a small
script that parses the raw files itself and returns reconciliation metrics. The same metrics are computed
deterministically from the loader's canonical tables, and the differences go back to the generator as review feedback.

The audit script follows the loader-module protocol (`load(raw)` + optional NOTES) so it runs on the same LoaderRunner
port, but its `load` returns a dict of metrics instead of tables.
"""
import traceback

import pandas as pd

from ..domain.parsing import norm_key
from .llm_text import extract_code
from .prompts.audit import AUDIT_SYSTEM, audit_fix_prompt, audit_prompt, audit_recheck_prompt

STATUSES = ("hoàn thành", "huỷ", "trả hàng", "đang giao")
INVALID = ("huỷ", "trả hàng")


# ---------------------------------------------------------------- metrics from canonical tables (deterministic)
def _month(s):
    return s.dt.strftime("%Y-%m")


def _strip(v):
    return v.strip() if isinstance(v, str) else v


def canonical_metrics(tables):
    """The auditor's metrics, computed from canonical tables. Missing sources -> None."""
    o = tables["orders"]
    m = {k: None for k in ("orders_by_month_status", "revenue_by_month", "n_lines", "n_products", "top_items",
                           "payments_total", "purchases_total", "n_dup_lines")}
    od = pd.to_datetime(o["order_date"], errors="coerce")
    st = o["status"] if "status" in o.columns else pd.Series("hoàn thành", index=o.index)
    obs = {}
    for (mo, s), n in o.groupby([_month(od), st]).size().items():
        obs.setdefault(mo, {})[s] = int(n)
    m["orders_by_month_status"] = obs
    valid = o.loc[~st.isin(INVALID), "order_id"]
    odate = pd.Series(od.values, index=o["order_id"].values)
    li = tables.get("lines")
    if isinstance(li, pd.DataFrame) and len(li) and "order_id" in li.columns:
        items = li[~li["is_fee"].fillna(False).astype(bool)] if "is_fee" in li.columns else li
        m["n_lines"] = int(len(items))
        if "product_code" in items.columns and items["product_code"].notna().mean() > 0.95:
            m["n_products"] = int(items["product_code"].dropna().astype(str).str.strip().nunique())
        elif "product_name" in items.columns:
            m["n_products"] = int(items["product_name"].dropna().map(norm_key).nunique())
        vl = li[li["order_id"].isin(valid)]
        if "amount" in vl.columns:
            mo = _month(vl["order_id"].map(odate))
            m["revenue_by_month"] = {k: float(v) for k, v in pd.to_numeric(vl["amount"], errors="coerce")
                                     .groupby(mo).sum().items()}
        cols = [c for c in li.columns if c not in ("_row", "_src")]
        try:
            m["n_dup_lines"] = int(li[cols].apply(lambda c: c.map(_strip)).duplicated().sum())
        except TypeError:
            m["n_dup_lines"] = 0
    elif "revenue" in o.columns:
        vo = o[o["order_id"].isin(valid)]
        m["revenue_by_month"] = {k: float(v) for k, v in pd.to_numeric(vo["revenue"], errors="coerce")
                                 .groupby(_month(od[vo.index])).sum().items()}
    pay = tables.get("payments")
    if isinstance(pay, pd.DataFrame) and len(pay) and "amount" in pay.columns:
        m["payments_total"] = float(pd.to_numeric(pay["amount"], errors="coerce").sum())
    pu = tables.get("purchases")
    if isinstance(pu, pd.DataFrame) and len(pu):
        if "cancelled" in pu.columns:
            pu = pu[~pu["cancelled"].fillna(False).astype(bool)]
        if "amount" in pu.columns:
            amt = pd.to_numeric(pu["amount"], errors="coerce")
        elif {"qty", "unit_cost"} <= set(pu.columns):
            amt = pd.to_numeric(pu["qty"], errors="coerce") * pd.to_numeric(pu["unit_cost"], errors="coerce")
        else:
            amt = None
        if amt is not None and amt.notna().any():
            m["purchases_total"] = float(amt.sum())
    return m


def item_qty_base(tables, name, code=None):
    """Total base quantity of one product over valid orders, matched by code, else name/alias. None if not found."""
    o, li = tables["orders"], tables.get("lines")
    if not isinstance(li, pd.DataFrame) or not len(li):
        return None
    valid = o.loc[~o["status"].isin(INVALID), "order_id"] if "status" in o.columns else o["order_id"]
    vl = li[li["order_id"].isin(valid)]
    q = vl["qty_base"] if "qty_base" in vl.columns else vl.get("qty")
    if q is None:
        return None
    q = pd.to_numeric(q, errors="coerce")
    if code is not None and "product_code" in vl.columns:
        hit = vl["product_code"].astype(str).str.strip().map(norm_key) == norm_key(code)
        if hit.any():
            return float(q[hit].sum())
    if name is None or "product_name" not in vl.columns:
        return None
    keys = {norm_key(name)}
    p = tables.get("products")
    if isinstance(p, pd.DataFrame) and "product_name" in p.columns:
        row = p[p["product_name"].map(norm_key) == norm_key(name)]
        if len(row) and "product_code" in p.columns and "product_code" in vl.columns:
            codes = set(row["product_code"].dropna().astype(str).map(norm_key))
            hit = vl["product_code"].astype(str).map(norm_key).isin(codes)
            if hit.any():
                return float(q[hit].sum())
    hit = vl["product_name"].map(norm_key).isin(keys)
    return float(q[hit].sum()) if hit.any() else None


# ---------------------------------------------------------------- comparison (deterministic)
def _num(x):
    try:
        v = float(x)
        return None if pd.isna(v) else v
    except (TypeError, ValueError):
        return None


def _differs(a, b, rel=0.005, abs_=1.0):
    return abs(a - b) > max(abs_, rel * max(abs(a), abs(b)))


def _norm_status(s):
    k = norm_key(s)
    for st in STATUSES:
        if norm_key(st) == k:
            return st
    return str(s)


def compare_metrics(audit, tables, max_items=8):
    """Human-readable discrepancies between the auditor's metrics and the canonical tables (empty list = agree)."""
    if not isinstance(audit, dict):
        return []
    c = canonical_metrics(tables)
    out = []
    a_obs = audit.get("orders_by_month_status")
    if isinstance(a_obs, dict) and a_obs:
        a_obs = {str(mo)[:7]: {_norm_status(s): _num(n) or 0 for s, n in (v or {}).items()} for mo, v in a_obs.items()}
        tot_a, tot_c, cells = {}, {}, []
        for mo in sorted(set(a_obs) | set(c["orders_by_month_status"])):
            av, cv = a_obs.get(mo, {}), c["orders_by_month_status"].get(mo, {})
            for s in sorted(set(av) | set(cv)):
                x, y = av.get(s, 0), cv.get(s, 0)
                tot_a[s] = tot_a.get(s, 0) + x
                tot_c[s] = tot_c.get(s, 0) + y
                if _differs(x, y, rel=0.01, abs_=1):
                    cells.append(f"{mo} {s!r}: auditor {x:g}, tables {y:g}")
        if cells:
            out.append("orders by status over the whole period: auditor "
                       f"{ {k: int(v) for k, v in tot_a.items()} }, tables { {k: int(v) for k, v in tot_c.items()} }")
            out.append(f"orders by month/status differ in {len(cells)} cells, e.g. " + "; ".join(cells[:max_items]))
    a_rev = audit.get("revenue_by_month")
    if isinstance(a_rev, dict) and a_rev and c["revenue_by_month"] is not None:
        cells = []
        for mo in sorted(set(map(lambda k: str(k)[:7], a_rev)) | set(c["revenue_by_month"])):
            x = _num(a_rev.get(mo, a_rev.get(mo + "-01"))) or 0.0
            y = c["revenue_by_month"].get(mo, 0.0)
            if _differs(x, y):
                cells.append(f"{mo}: auditor {x:,.0f}, tables {y:,.0f}")
        if cells:
            out.append(f"valid revenue (rulebook §1) differs in {len(cells)} months, e.g. " + "; ".join(cells[:max_items]))
    for k, label, rel in (("n_lines", "number of item lines", 0.01), ("n_products", "distinct products", 0.02)):
        x, y = _num(audit.get(k)), c[k]
        if x is not None and y is not None and _differs(x, y, rel=rel, abs_=0):
            out.append(f"{label}: auditor {x:g}, tables {y:g}")
    for k, label in (("payments_total", "payments total"), ("purchases_total", "purchases total")):
        x, y = _num(audit.get(k)), c[k]
        if x is not None and y is None and x > 0:
            out.append(f"{label}: auditor found {x:,.0f} in the raw data, but the tables have no such data")
        elif x is not None and y is not None and _differs(x, y):
            out.append(f"{label}: auditor {x:,.0f}, tables {y:,.0f}")
    if c["n_dup_lines"]:
        out.append(f"tables still contain {c['n_dup_lines']} lines identical to another line of the same order "
                   f"(auditor dropped {audit.get('n_dup_rows')} exact duplicate rows)")
    tops = audit.get("top_items")
    if isinstance(tops, list):
        for it in tops[:5]:
            if not isinstance(it, dict):
                continue
            x = _num(it.get("qty_base"))
            y = item_qty_base(tables, it.get("name"), it.get("code"))
            if x is None:
                continue
            if y is None:
                out.append(f"top item {it.get('name')!r} (code {it.get('code')}): auditor base qty {x:g}, not found in "
                           f"lines by code or name (abbreviation / name variant not expanded?)")
            elif _differs(x, y, rel=0.01, abs_=0.5):
                out.append(f"top item {it.get('name')!r}: base qty over valid orders auditor {x:g}, tables {y:g}")
    return out


def audit_facts(audit):
    """Short facts the auditor saw in the raw data (dropped rows, judgement calls), shown with the discrepancies."""
    if not isinstance(audit, dict):
        return ""
    keys = ("n_dup_rows", "n_subtotal_rows", "n_header_rows", "notes")
    return "; ".join(f"{k}={audit.get(k)!r}"[:600] for k in keys if audit.get(k) not in (None, "", 0))


# ---------------------------------------------------------------- the auditor agent
class LoaderAuditor:
    """Writes (once per business) and runs an independent reconciliation script; compares it to loader tables."""

    def __init__(self, llm, runner, log=print, max_fix=1):
        self.llm = llm
        self.runner = runner
        self.log = log
        self.max_fix = max_fix
        self._cache = {}  # biz_id -> (code, metrics) for the current process
        self._convo = {}  # biz_id -> auditor conversation (for the re-check round)

    def metrics(self, biz_id, readme, profile, rulebook, raw, models=None):
        """Return (audit_code, metrics_dict) or (code, None) when the auditor could not produce metrics."""
        if biz_id in self._cache:
            return self._cache[biz_id]
        convo = [{"role": "user", "text": audit_prompt(biz_id, readme, profile, rulebook)}]
        code, metrics = self._run_convo(biz_id, convo, raw, models, "audit")
        self._cache[biz_id] = (code, metrics)
        self._convo[biz_id] = convo
        return code, metrics

    def recheck(self, biz_id, discrepancies, loader_notes, raw, models=None):
        """Show the auditor the disagreements (never the loader code); it re-verifies and may correct its script.
        Returns the (possibly updated) (code, metrics)."""
        code, metrics = self._cache.get(biz_id, (None, None))
        convo = self._convo.get(biz_id)
        if convo is None or metrics is None:
            return code, metrics
        convo = [convo[0], {"role": "model", "text": f"```python\n{code}\n```"},
                 {"role": "user", "text": audit_recheck_prompt(discrepancies, loader_notes)}]
        text, model = self.llm.generate(convo, system=AUDIT_SYSTEM, temperature=0.1, tag=f"audit-recheck:{biz_id}",
                                        models=models)
        if text.strip().strip("`").strip().upper() == "OK" or "def load" not in extract_code(text):
            self.log(f"[{biz_id}] auditor re-check: keeps its metrics")
            return code, metrics
        new_code, new_metrics = self._run_convo(biz_id, convo, raw, models, "audit-recheck", first_text=text)
        if new_metrics is None:
            return code, metrics
        self.log(f"[{biz_id}] auditor re-check: revised its script")
        self._cache[biz_id] = (new_code, new_metrics)
        return new_code, new_metrics

    def _run_convo(self, biz_id, convo, raw, models, tag, first_text=None):
        code, metrics = None, None
        for i in range(self.max_fix + 1):
            if i == 0 and first_text is not None:
                text, model = first_text, "(re-check)"
            else:
                text, model = self.llm.generate(convo, system=AUDIT_SYSTEM, temperature=0.1, tag=f"{tag}{i}:{biz_id}",
                                                models=models)
            code = extract_code(text)
            try:
                metrics, _ = self.runner.run(code, dict(raw))
                if not isinstance(metrics, dict):
                    raise TypeError(f"load(raw) must return a dict of metrics, got {type(metrics).__name__}")
                self.log(f"[{biz_id}] auditor ({model}) metrics: {str({k: v for k, v in metrics.items() if k != 'orders_by_month_status'})[:400]}")
                break
            except Exception:  # noqa: BLE001
                err = traceback.format_exc()
                self.log(f"[{biz_id}] auditor script failed (try {i}): {err.strip().splitlines()[-1][:200]}")
                metrics = None
                convo += [{"role": "model", "text": f"```python\n{code}\n```"},
                          {"role": "user", "text": audit_fix_prompt(err)}]
        return code, metrics
