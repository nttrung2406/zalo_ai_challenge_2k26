"""Stage B use case: the LLM writes short programs against the canonical tables + rules library, run in a sandbox.

Per batch of questions:
  1. one call writes a program per question; each runs in the sandbox;
  2. deterministic sanity flags are computed per result (errors, lookup-failure Unanswerable, 0 / empty / implausible
     values, answer type inconsistent with the wording, undefined judgement terms);
  3. one reviewer call sees questions, programs, results and flags and returns revised programs only where needed;
     revised programs run and the better result (fewer / milder flags) is kept;
  4. up to `max_fix` more reviewer rounds, only for questions whose result is still an error or severely flagged.
So a batch costs 2-3 LLM calls.

With several `voters` (model preference lists), step 1 runs once per voter in parallel and each question keeps the
majority result (agreement = the scorer's own equality); disagreement is a [2] flag, and the reviewer sees the
competing programs and results side by side.
"""
import difflib
import json
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from ..domain.scoring import score_one
from .answer_checks import coerce_record, sanity_flags, severity
from .llm_text import extract_json
from .prompts.answer import SYSTEM, batch_prompt, business_context, review_prompt
from .prompts.freeform import FREE_API_DOC


def _revenue_scale(B):
    try:
        v = float(B.t["lines"]["amount"].sum())
        return v if v > 0 else None
    except Exception:  # noqa: BLE001
        return None


def _error_hint(B, err):
    """For a KeyError/AttributeError on an unknown table or column, list what does exist (closest first)."""
    first = str(err).splitlines()[0] if str(err).strip() else ""
    if not re.match(r"(KeyError|AttributeError)", first):
        return ""
    names = re.findall(r"['\"]([^'\"]+)['\"]", first)
    if not names:
        return ""
    name, tables = names[-1], getattr(B, "t", None) or {}
    cols = sorted({c for df in tables.values() for c in getattr(df, "columns", [])} | set(tables))
    close = difflib.get_close_matches(name, cols, n=5, cutoff=0.4)
    listing = "; ".join(f"{k}({', '.join(map(str, getattr(v, 'columns', [])))})" for k, v in tables.items())
    return (f" | HINT: '{name}' is not a canonical table/column" + (f" (closest: {close})" if close else "") +
            f". Tables: {listing[:900]}")


def _show(res, limit=500):
    if "error" in res:
        lines = [ln for ln in str(res["error"]).strip().splitlines() if ln.strip()]
        return "ERROR " + " / ".join(lines[:1] + lines[-2:])[:limit]
    rec = {k: v for k, v in (res.get("result") or {}).items() if k != "id"}
    return json.dumps(rec, ensure_ascii=False, default=str)[:limit]


class _Attempt:
    __slots__ = ("code", "res", "flags", "stage", "alts")

    def __init__(self, code, res, flags, stage):
        self.code, self.res, self.flags, self.stage = code, res, flags, stage
        self.alts = []  # disagreeing voters' attempts, shown to the reviewer

    @property
    def sev(self):
        return severity(self.flags)

    @property
    def rtype(self):
        return (self.res.get("result") or {}).get("type")


def better(new, old):
    """Keep the reviewer's revision unless it is worse than what we had."""
    if "error" in new.res:
        return "error" in old.res and new.sev <= old.sev  # both broken: take the newer
    if "error" in old.res:
        return True
    if new.rtype == "abstain":
        return old.sev >= 2 or old.rtype == "abstain"
    return new.sev <= old.sev


def _agree(a, b):
    ra, rb = a.res.get("result"), b.res.get("result")
    return bool(ra and rb) and score_one(ra, rb) == 1


def vote(attempts):
    """The majority answer among the voters' results (abstain / error = no vote); ties go to the milder flags, then
    to the earlier voter. Flags the winner when voters disagree and attaches one attempt per losing answer."""
    groups = []
    for a in attempts:
        if "result" not in a.res or a.rtype == "abstain":
            continue
        g = next((g for g in groups if _agree(g[0], a)), None)
        if g is None:
            groups.append([a])
        else:
            g.append(a)
    if not groups:
        return min(attempts, key=lambda a: ("error" in a.res, a.sev))
    groups.sort(key=lambda g: (-len(g), min(x.sev for x in g)))
    best = min(groups[0], key=lambda a: a.sev)
    if len(groups) > 1 or len(groups[0]) < len(attempts):
        others = [min(g, key=lambda a: a.sev) for g in groups[1:]] + \
                 [a for a in attempts if "result" not in a.res or a.rtype == "abstain"][:1]
        best.alts = others
        best.flags = best.flags + [(2, f"voters disagree: {len(groups[0])}/{len(attempts)} gave this result; the "
                                       f"other programs are shown as ALT — decide which one follows the question "
                                       f"and the rulebook")]
    return best


class QuestionAnsweringService:
    def __init__(self, llm, sandbox, log=print, batch_size=8, max_fix=1, review=True, voters=None,
                 review_models=None):
        self.voters = voters or [None]  # model preference lists; None = the LLM's default order
        self.review_models = review_models
        self.llm = llm
        self.sandbox = sandbox
        self.log = log
        self.batch_size = batch_size
        self.max_fix = max_fix
        self.review = review
        self.calls = Counter()

    def solve(self, B, readme, rulebook, questions, examples_fn=None, env=None, raw=None):
        """Return {qid: {"record": ..., "code": ..., "history": [...]}}.

        env: extra sandbox globals (e.g. RAW, README, raw helpers); raw: the raw tables, summarized in the prompt."""
        free = getattr(B, "kind", None) == "free"
        self._api_doc = FREE_API_DOC if free else None
        ctx = business_context(B.biz_id, readme, B.notes, B.t, raw, free=free)
        scale = None if free else _revenue_scale(B)
        out = {}
        for i in range(0, len(questions), self.batch_size):
            qs = questions[i:i + self.batch_size]
            ex = examples_fn(qs) if examples_fn and not free else []  # the bank holds sales-shop programs
            with ThreadPoolExecutor(len(self.voters)) as pool:
                per_voter = list(pool.map(lambda v: self._batch_codes(B.biz_id, ctx, rulebook, qs, ex, i, v),
                                          self.voters))
            # model reasoning per question, in call order (a batch call's reasoning covers every question in it)
            think = {q["id"]: [t for _, t in per_voter if t] for q in qs}
            per_voter = [codes for codes, _ in per_voter]
            best, hist = {}, {q["id"]: [] for q in qs}
            for q in qs:
                tries = []
                for n, codes in enumerate(per_voter):
                    stage = "batch" if n == 0 else f"vote{n}"
                    tries.append(self._attempt(B, q, codes.get(q["id"]), rulebook, scale, env, stage))
                hist[q["id"]].extend(tries)
                best[q["id"]] = vote(tries) if len(tries) > 1 else tries[0]
            if self.review:
                self._review_rounds(B, ctx, rulebook, qs, ex, scale, env, best, hist, think)
            for q in qs:
                a = best[q["id"]]
                rec = {"id": q["id"], **a.res["result"]} if "result" in a.res else {"id": q["id"], "type": "abstain"}
                out[q["id"]] = {"record": rec, "code": a.code, "thinking": think[q["id"]] or None,
                                "output": a.res.get("result", a.res.get("error")), "stdout": a.res.get("stdout"),
                                "history": [{"stage": h.stage, "code": h.code, "flags": [m for _, m in h.flags],
                                             **h.res} for h in hist[q["id"]]]}
        return out

    # ------------------------------------------------------------------ steps
    def _llm(self, prompt, tag, temperature, models=None):
        """-> (text, model, thinking); thinking is the model's reasoning for this call, or None."""
        self.calls[tag.split(":")[0]] += 1
        text, model = self.llm.generate(prompt, system=SYSTEM, temperature=temperature, tag=tag, json_mode=False,
                                        models=models)
        return text, model, getattr(self.llm, "last_thinking", lambda: None)()

    def _batch_codes(self, biz_id, ctx, rulebook, qs, ex, i, models=None):
        t0, codes, model, thinking = time.time(), {}, None, None
        try:
            text, model, thinking = self._llm(batch_prompt(ctx, rulebook, qs, ex, getattr(self, "_api_doc", None)),
                                              f"batch:{biz_id}", 0.1, models)
            codes = extract_json(text)
        except Exception as e:  # noqa: BLE001
            self.log(f"[{biz_id}] batch {i} LLM/parse error: {e}")
        self.log(f"[{biz_id}] batch {i}-{i + len(qs)} codes={len(codes)} {time.time() - t0:.0f}s model={model}")
        return (codes if isinstance(codes, dict) else {}), thinking

    def _run(self, B, code, asof, env):
        if not code or not isinstance(code, str):
            return {"error": "no code was produced"}
        if env is None:
            return self.sandbox.run(B, code, asof)
        return self.sandbox.run(B, code, asof, env=env)

    def _attempt(self, B, q, code, rulebook, scale, env, stage):
        res = self._run(B, code, q["as_of_date"], env)
        if "result" in res:
            res = {**res, "result": coerce_record(q["question"], res["result"])}
        flags = sanity_flags(q["question"], res, rulebook, scale)
        if "error" in res:
            hint = _error_hint(B, res["error"])
            flags = [(s, m + hint) for s, m in flags]
        return _Attempt(code, res, flags, stage)

    def _review_rounds(self, B, ctx, rulebook, qs, ex, scale, env, best, hist, think=None):
        todo = list(qs)
        for rnd in range(1 + self.max_fix):
            if rnd > 0:  # later rounds: only what is still broken / severely flagged
                todo = [q for q in todo if "error" in best[q["id"]].res or best[q["id"]].sev >= 3]
            if not todo:
                return
            items = [{"id": q["id"], "as_of_date": q["as_of_date"], "question": q["question"],
                      "code": best[q["id"]].code, "result": _show(best[q["id"]].res),
                      "stdout": (best[q["id"]].res.get("stdout") or "")[-600:],
                      "flags": [f"[{s}] {m}" for s, m in best[q["id"]].flags],
                      "alts": [{"code": a.code, "result": _show(a.res, 300)} for a in best[q["id"]].alts]}
                     for q in todo]
            try:
                text, _, thinking = self._llm(review_prompt(ctx, rulebook, items, ex, getattr(self, "_api_doc", None)),
                                              f"review{rnd}:{B.biz_id}:{qs[0]['id']}", 0.2, self.review_models)
                if thinking and think is not None:
                    for q in todo:
                        think[q["id"]].append(thinking)
                revised = extract_json(text)
            except Exception as e:  # noqa: BLE001
                self.log(f"[{B.biz_id}] review{rnd} LLM/parse error: {e}")
                return
            if not isinstance(revised, dict):
                return
            changed = []
            for q in todo:
                code = revised.get(q["id"])
                if not code or not isinstance(code, str) or code.strip().upper() == "KEEP" \
                        or code.strip() == (best[q["id"]].code or "").strip():
                    continue
                a = self._attempt(B, q, code, rulebook, scale, env, f"review{rnd}")
                hist[q["id"]].append(a)
                if better(a, best[q["id"]]):
                    best[q["id"]] = a
                    changed.append(q["id"])
            n_rev = sum(1 for v in revised.values() if isinstance(v, str) and v.strip().upper() != "KEEP")
            self.log(f"[{B.biz_id}] review{rnd}: {len(items)} shown, {n_rev} revised, {len(changed)} kept")
            todo = [q for q in todo if (isinstance(revised.get(q["id"]), str) and revised[q["id"]].strip().upper()
                                        != "KEEP") or "error" in best[q["id"]].res]
