"""Re-implementation of the DataMate scorer (Evaluation.md + rulebook §9). Pure: no file access."""
import math
import re
import unicodedata
from collections import Counter, defaultdict


def norm_str(s):
    s = unicodedata.normalize("NFC", str(s)).lower()
    s = "".join(ch if (ch.isalnum() or ch.isspace()) else " " for ch in s)
    return re.sub(r"\s+", " ", s).strip()


def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def num_eq(a, b, pct=False):
    if not (_is_num(a) and _is_num(b)):
        return False
    if pct:
        a, b = round(a, 2), round(b, 2)
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-6)


def str_eq(a, forms):
    if not isinstance(a, str):
        return False
    na = norm_str(a)
    return any(na == norm_str(f) for f in forms if f is not None)


def elem_eq(a, ref, aliases):
    if isinstance(ref, str):
        return str_eq(a, [ref] + list(aliases or []))
    if _is_num(ref):
        return num_eq(a, ref)
    return a == ref


def _alias_for(alias, i):
    if not alias:
        return []
    if isinstance(alias, list) and i < len(alias) and isinstance(alias[i], list):
        return alias[i]
    return []


def score_one(ref, sub):
    """Return 1 (correct), 0 (abstain), -1 (wrong)."""
    if sub is None or sub.get("type") in (None, "abstain"):
        return 0
    rt, st = ref["type"], sub["type"]
    if rt != st:
        return -1
    if rt == "unanswerable":
        return 1
    ra, sa, alias = ref.get("answer"), sub.get("answer"), ref.get("alias") or []
    ok = False
    if rt == "number":
        ok = num_eq(sa, ra)
    elif rt == "percent":
        ok = num_eq(sa, ra, pct=True)
    elif rt in ("date",):
        ok = isinstance(sa, str) and sa == ra
    elif rt == "boolean":
        ok = isinstance(sa, bool) and sa == ra
    elif rt == "string":
        flat = [x for x in alias if isinstance(x, str)] + [y for x in alias if isinstance(x, list) for y in x]
        ok = str_eq(sa, [ra] + flat)
    elif rt == "list":
        ok = isinstance(sa, list) and len(sa) == len(ra) and all(
            elem_eq(a, r, _alias_for(alias, i)) for i, (a, r) in enumerate(zip(sa, ra)))
    elif rt == "table":
        ok = table_eq(sa, ra, alias)
    return 1 if ok else -1


def table_eq(sa, ra, alias):
    if not isinstance(sa, dict) or not isinstance(sa.get("rows"), list) or not isinstance(sa.get("columns"), list):
        return False
    rc, sc = ra["columns"], sa["columns"]
    if len(rc) != len(sc) or len(sa["rows"]) != len(ra["rows"]):
        return False
    # column mapping: by normalized name if all match, else by position
    nrc, nsc = [norm_str(c) for c in rc], [norm_str(c) for c in sc]
    if sorted(nrc) == sorted(nsc):
        perm = [nsc.index(c) for c in nrc]
    else:
        perm = list(range(len(rc)))
    used = [False] * len(sa["rows"])
    for i, rrow in enumerate(ra["rows"]):
        al = _alias_for(alias, i)
        found = False
        for j, srow in enumerate(sa["rows"]):
            if used[j] or not isinstance(srow, list) or len(srow) != len(rrow):
                continue
            if all(elem_eq(srow[perm[k]], rrow[k], al if k == 0 else []) for k in range(len(rrow))):
                used[j] = found = True
                break
        if not found:
            return False
    return True


def evaluate(refs, subs, questions=None):
    sub_by = {s["id"]: s for s in subs}
    res = {r["id"]: score_one(r, sub_by.get(r["id"])) for r in refs}
    n = len(res)
    c = Counter(res.values())
    out = {"N": n, "correct": c[1], "wrong": c[-1], "abstain": c[0], "PA": (c[1] - c[-1]) / n if n else 0}
    if questions:
        biz = {q["id"]: q["business_id"] for q in questions}
        per = defaultdict(Counter)
        for i, s in res.items():
            per[biz.get(i)][s] += 1
        out["per_business"] = {b: {"n": sum(v.values()), "PA": round((v[1] - v[-1]) / sum(v.values()), 3),
                                   "c": v[1], "w": v[-1], "a": v[0]} for b, v in sorted(per.items())}
    return out, res
