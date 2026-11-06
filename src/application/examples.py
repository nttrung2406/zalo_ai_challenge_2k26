"""Few-shot examples: retrieve verified (question, code) pairs by IDF-weighted word overlap; build the bank."""
import ast
import math
import re
from collections import Counter

from ..domain.parsing import norm_key

# casual / teen-code spellings -> canonical words, so 'dthu th3' retrieves 'doanh thu tháng 3' examples
_SYN = {
    "dthu": "doanh thu", "doanhthu": "doanh thu", "th": "thang", "bn": "bao nhieu", "bnhiu": "bao nhieu",
    "bnh": "bao nhieu", "nhiu": "nhieu", "sp": "san pham", "mon": "mat hang", "dh": "don", "nv": "nhan vien",
    "kh": "khach", "hqua": "hom qua", "hnay": "hom nay", "ko": "khong", "hok": "khong", "dc": "duoc",
    "z": "", "vay": "", "ha": "", "nhi": "", "oi": "", "nhe": "",
}


class ExampleRetriever:
    def __init__(self, items):
        self.items = list(items)
        self.toks = [self._tok(e["question"]) for e in self.items]
        df = Counter(t for ts in self.toks for t in set(ts))
        n = max(1, len(self.items))
        self.idf = {t: math.log(n / c) + 1 for t, c in df.items()}

    @staticmethod
    def _tok(s):
        s = str(s).replace("%", " phan tram ")
        s = re.sub(r"\d+", "#", norm_key(s))
        w = []
        for t in s.split():
            w.extend(_SYN.get(t, t).split())
        return set(w) | {a + "_" + b for a, b in zip(w, w[1:])}

    def get(self, qs, exclude_biz=None, k_per_q=2, k_total=8):
        """Examples for a batch of questions, never from `exclude_biz` (avoid leakage when evaluating)."""
        seen, out, seen_q = set(), [], set()
        for q in qs:
            qt = self._tok(q["question"])
            scored = []
            for i, (e, et) in enumerate(zip(self.items, self.toks)):
                if exclude_biz and e.get("business_id") == exclude_biz:
                    continue
                inter = qt & et
                if inter:
                    scored.append((sum(self.idf.get(t, 1) for t in inter) / (1 + 0.1 * len(qt ^ et)), i))
            taken = 0
            for _, i in sorted(scored, reverse=True):
                if taken >= k_per_q:
                    break
                key = norm_key(self.items[i]["question"])
                ckey = re.sub(r"\d+", "#", re.sub(r"'[^']*'|\"[^\"]*\"", "S", self.items[i].get("code", "")))
                if i in seen or key in seen_q or ckey in seen_q:  # skip near-identical programs
                    continue
                seen.add(i)
                seen_q.update((key, ckey))
                out.append(self.items[i])
                taken += 1
        return out[:k_total]


def verified_examples(log_entries):
    """Keep scored-correct (question, code) pairs from per-question run logs."""
    items, seen = [], set()
    for e in log_entries:
        if e.get("score") == 1 and e.get("code") and e["id"] not in seen:
            seen.add(e["id"])
            items.append({"id": e["id"], "business_id": e["business_id"], "question": e["question"],
                          "as_of_date": e["as_of_date"], "code": e["code"], "type": e["final"]["type"]})
    return items


# ---------------------------------------------------------------- bank from hand-written (strong-agent) programs
_FILE_ACCESS = re.compile(r"(/home/|/tmp/|/data/|\bopen\(|read_csv|read_excel|read_pickle|pickle|sqlite3|"
                          r"\bprelude\b|__file__|\bos\.|\bexec\(|\bimport\b)")


def _names(node):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _targets(node):
    out = set()
    for t in getattr(node, "targets", []) + [getattr(node, "target", None)]:
        if isinstance(t, ast.Name):
            out.add(t.id)
        elif isinstance(t, (ast.Tuple, ast.List)):
            out |= {n.id for n in t.elts if isinstance(n, ast.Name)}
    return out


def _patches_tables(src):
    return "B.t[" in src or re.search(r"\bB\.\w+\s*=", src) is not None


def prune_program(code):
    """Make a shop-specific program portable: drop statements that patch B's tables (and everything derived from
    them), and helper functions the answer never uses. Returns the new source, or None when nothing usable is left
    or the program reads files."""
    if not code or _FILE_ACCESS.search(code):
        return None
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    defs, body, tainted = {}, [], set()
    for st in tree.body:
        if isinstance(st, (ast.FunctionDef, ast.ClassDef)):
            defs[st.name] = st
            continue
        src = ast.get_source_segment(code, st) or ast.unparse(st)
        if _patches_tables(src) or (_names(st) & tainted):
            tainted |= _targets(st)
            continue
        body.append(st)
    if not body or not any("answer" in _names(s) or "Unanswerable" in _names(s) for s in body):
        return None
    need, todo = set(), set().union(*(_names(s) for s in body))
    while todo:
        n = todo.pop()
        if n in defs and n not in need:
            need.add(n)
            todo |= _names(defs[n])
    for n in need:
        if _patches_tables(ast.unparse(defs[n])) or (_names(defs[n]) & tainted):
            return None
    kept = [st for st in tree.body if (isinstance(st, (ast.FunctionDef, ast.ClassDef)) and st.name in need)
            or st in body]
    return "\n".join(ast.unparse(st) for st in kept)


def bank_candidates(codes, questions, answers):
    """codes {qid: code}, questions {qid: q}, answers {qid: reference record} -> portable example candidates."""
    out = []
    for qid, code in codes.items():
        q, ref = questions.get(qid), answers.get(qid)
        if not q or not ref or ref.get("type") == "abstain":
            continue
        pc = prune_program(code)
        if pc is None:
            continue
        out.append({"id": qid, "business_id": q["business_id"], "question": q["question"],
                    "as_of_date": q["as_of_date"], "code": pc, "type": ref["type"]})
    return out
