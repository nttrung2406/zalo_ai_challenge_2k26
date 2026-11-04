"""Use case: re-execute the code already logged for each question against the current rules library and loaders.

No LLM calls: used after library/loader fixes. Every code version in a question's history is tried, newest first;
the first one that now produces a result wins.
"""
import time
from collections import defaultdict

from ..domain.periods import set_calendar
from ..domain.scoring import score_one


class ReplayRun:
    def __init__(self, split, canon, sandbox, sink):
        self.split = split
        self.canon = canon
        self.sandbox = sandbox
        self.sink = sink

    def __call__(self, entries):
        set_calendar(self.split.calendar())
        rulebook = self.split.rulebook()
        refs = self.split.answers()
        by_biz = defaultdict(list)
        for e in entries:
            by_biz[e["business_id"]].append(e)
        changed = 0
        for biz_id, es in sorted(by_biz.items()):
            B = self.canon.business(self.split.business_dir(biz_id), es[0]["as_of_date"], rulebook)
            for e in es:
                q = {k: e[k] for k in ("id", "business_id", "question", "as_of_date")}
                codes = [h.get("code") for h in reversed(e.get("history") or []) if h.get("code")]
                t0, record, code, res = time.time(), None, e.get("code"), {}
                for c in dict.fromkeys(codes):  # unique, newest first
                    res = self.sandbox.run(B, c, q["as_of_date"])
                    if "result" in res:
                        record, code = {"id": q["id"], **res["result"]}, c
                        break
                if record is None:
                    record = {"id": q["id"], "type": "abstain"}
                if record != e["final"]:
                    changed += 1
                hist = (e.get("history") or []) + [{"replay": True, "code": code, **res}]
                ref = refs.get(q["id"])
                self.sink.write(q, record, code, hist, time.time() - t0, ref=ref,
                                score=score_one(ref, record) if ref else None)
            self.sink.log(f"[{biz_id}] replayed {len(es)} questions")
        self.sink.log(f"replay: {changed} answers changed")
        return changed
