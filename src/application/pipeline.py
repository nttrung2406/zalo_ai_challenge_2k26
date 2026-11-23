"""Use case: answer every question of a split, business by business; score when reference answers exist."""
import json
import time
from collections import defaultdict
from types import MappingProxyType

from ..domain.business import set_counted_statuses
from ..domain.periods import set_calendar
from ..domain.raw_tables import loader_namespace
from ..domain.scoring import evaluate, score_one


def answer_env(raw, readme):
    """Extra read-only globals for answer programs: RAW (raw key -> header=None frame), README, raw-table helpers."""
    env = {k: v for k, v in loader_namespace().items() if k not in ("pd", "np", "re") and not k.startswith("_")}
    env.update(RAW=MappingProxyType(dict(raw or {})), README=readme or "")
    return env


class RunSplit:
    def __init__(self, split, canon, qa, sink, retriever=None, exclude_same_biz=True, raw_source=None):
        self.split = split
        self.raw_source = raw_source
        self.canon = canon
        self.qa = qa
        self.sink = sink
        self.retriever = retriever
        self.exclude_same_biz = exclude_same_biz

    def __call__(self, biz_filter=None, limit=None):
        rulebook = self.split.rulebook()
        set_calendar(self.split.calendar())
        self.sink.log(f"counted order statuses: {set_counted_statuses(rulebook)}")
        questions = self.split.questions()
        refs = self.split.answers()
        by_biz = defaultdict(list)
        for q in questions:
            if not biz_filter or q["business_id"] in biz_filter:
                by_biz[q["business_id"]].append(q)
        if limit:
            by_biz = {b: v[:limit] for b, v in by_biz.items()}
        done = self.sink.done_ids()
        for biz_id, qs in sorted(by_biz.items()):
            todo = [q for q in qs if q["id"] not in done]
            if todo:
                self._run_business(biz_id, todo, rulebook, refs)
            if refs:
                self._report(f"[{biz_id}]", refs, {q["id"] for q in qs})
        if refs:
            self._report("OVERALL", refs, {q["id"] for v in by_biz.values() for q in v}, full=True)
        return self.sink.records()

    def _run_business(self, biz_id, qs, rulebook, refs):
        log = self.sink.log
        biz_dir = self.split.business_dir(biz_id)
        t0 = time.time()
        try:
            B = self.canon.business(biz_dir, qs[0]["as_of_date"], rulebook)
        except Exception as e:  # noqa: BLE001
            log(f"[{biz_id}] LOADER FAILED: {e!r}; abstaining on {len(qs)} questions")
            for q in qs:
                self._write(q, {"id": q["id"], "type": "abstain"}, None, [], time.time() - t0, refs)
            return
        log(f"[{biz_id}] loaded in {time.time() - t0:.1f}s; {len(qs)} questions")
        readme = self.canon.readme(biz_dir)
        raw = None
        if self.raw_source is not None:
            try:
                raw = self.raw_source.load_raw(biz_dir)
            except Exception as e:  # noqa: BLE001
                log(f"[{biz_id}] raw files unavailable to answer code: {e!r}")
        env = answer_env(raw, readme) if raw is not None else None
        ex_fn = None
        if self.retriever is not None:
            excl = biz_id if self.exclude_same_biz else None
            ex_fn = lambda batch: self.retriever.get(batch, exclude_biz=excl)  # noqa: E731
        qs = sorted(qs, key=lambda q: (q["as_of_date"], q["id"]))  # keep batches coherent in as-of date
        bs = self.qa.batch_size
        for i in range(0, len(qs), bs):
            chunk = qs[i:i + bs]
            tq = time.time()
            res = self.qa.solve(B, readme, rulebook, chunk, ex_fn, env=env, raw=raw)
            el = time.time() - tq  # each question is timed from when its batch starts (submission guide 3.3)
            for q in chunk:
                r = res[q["id"]]
                self._write(q, r["record"], r["code"], r["history"], el, refs,
                            extra={k: r.get(k) for k in ("thinking", "output", "stdout")})

    def _write(self, q, record, code, history, elapsed, refs, extra=None):
        ref = refs.get(q["id"])
        score = score_one(ref, record) if ref else None
        self.sink.write(q, record, code, history, elapsed, ref=ref, score=score, extra=extra)

    def _report(self, label, refs, ids, full=False):
        subs = [s for s in self.sink.records() if s["id"] in ids]
        o, _ = evaluate([refs[i] for i in ids if i in refs], subs)
        if full:
            self.sink.log(f"{label} " + json.dumps(o))
        else:
            self.sink.log(f"{label} PA={o['PA']:.3f} c={o['correct']} w={o['wrong']} a={o['abstain']}")
