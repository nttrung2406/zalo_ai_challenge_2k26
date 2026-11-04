"""Stage B use case: the LLM writes short programs against the canonical tables + rules library, run in a sandbox."""
import time

from .llm_text import extract_code, extract_json
from .prompts.answer import SYSTEM, batch_prompt, business_context, fix_prompt


class QuestionAnsweringService:
    def __init__(self, llm, sandbox, log=print, batch_size=8, max_fix=1):
        self.llm = llm
        self.sandbox = sandbox
        self.log = log
        self.batch_size = batch_size
        self.max_fix = max_fix

    def solve(self, B, readme, rulebook, questions, examples_fn=None):
        """Return {qid: {"record": ..., "code": ..., "history": [...]}}."""
        ctx = business_context(B.biz_id, readme, B.notes, B.t)
        out = {}
        for i in range(0, len(questions), self.batch_size):
            qs = questions[i:i + self.batch_size]
            ex = examples_fn(qs) if examples_fn else []
            codes = self._batch_codes(B.biz_id, ctx, rulebook, qs, ex, i)
            for q in qs:
                code = codes.get(q["id"]) if isinstance(codes, dict) else None
                out[q["id"]] = self._run_with_fix(B, ctx, rulebook, q, code, ex)
        return out

    def _batch_codes(self, biz_id, ctx, rulebook, qs, ex, i):
        t0, codes, model = time.time(), {}, None
        try:
            text, model = self.llm.generate(batch_prompt(ctx, rulebook, qs, ex), system=SYSTEM, temperature=0.1,
                                            tag=f"batch:{biz_id}", json_mode=False)
            codes = extract_json(text)
        except Exception as e:  # noqa: BLE001
            self.log(f"[{biz_id}] batch {i} LLM/parse error: {e}")
        self.log(f"[{biz_id}] batch {i}-{i + len(qs)} codes={len(codes)} {time.time() - t0:.0f}s model={model}")
        return codes

    def _run_with_fix(self, B, ctx, rulebook, q, code, ex):
        hist = []
        for attempt in range(self.max_fix + 1):
            res = self.sandbox.run(B, code, q["as_of_date"]) if code else {"error": "no code was produced"}
            hist.append({"code": code, **res})
            if "result" in res:
                return {"record": {"id": q["id"], **res["result"]}, "code": code, "history": hist}
            if attempt < self.max_fix:
                try:
                    text, _ = self.llm.generate(fix_prompt(ctx, rulebook, q, code or "", res["error"], ex),
                                                system=SYSTEM, temperature=0.2, tag=f"fix{attempt}:{q['id']}")
                    code = extract_code(text)
                except Exception as e:  # noqa: BLE001
                    self.log(f"fix LLM error {e}")
                    break
        return {"record": {"id": q["id"], "type": "abstain"}, "code": code, "history": hist}
