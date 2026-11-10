"""ResultSink adapter: appends to <out>/submission.jsonl, one JSON log per question in <out>/logs/, run.log."""
import json
import os



class JsonlResultSink:
    def __init__(self, out_dir, echo=True):
        self.out_dir = out_dir
        self.echo = echo
        os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
        self.sub_path = os.path.join(out_dir, "submission.jsonl")
        self._log = open(os.path.join(out_dir, "run.log"), "a", encoding="utf-8")

    def done_ids(self):
        return {r["id"] for r in self.records()}

    def records(self):
        if not os.path.exists(self.sub_path):
            return []
        out = []
        with open(self.sub_path, encoding="utf-8") as f:
            for line in f:  # skip a line cut short by a stopped run instead of failing
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
        return out

    def write(self, question, record, code, history, elapsed, ref=None, score=None, extra=None):
        """Append the answer, then write the per-question log. Required log fields (submission guide 3.3): id,
        answer, elapsed_ms, thinking (model reasoning per call, in call order; null when none), code (the program
        actually executed for the final answer) and output (its return value or error)."""
        with open(self.sub_path, "a", encoding="utf-8") as f:  # one short O_APPEND write: safe across processes
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        extra = extra or {}
        entry = {"id": question["id"], "answer": {k: v for k, v in record.items() if k != "id"},
                 "elapsed_ms": max(0, int(round(elapsed * 1000))), "thinking": extra.get("thinking"),
                 "code": code, "output": extra.get("output"), "stdout": extra.get("stdout"),
                 "business_id": question["business_id"], "question": question["question"],
                 "as_of_date": question["as_of_date"], "final": record, "elapsed_sec": round(elapsed, 2),
                 "history": history}
        if ref is not None:
            entry["ref"] = ref
            entry["score"] = score
        with open(os.path.join(self.out_dir, "logs", f"{question['id']}.json"), "w", encoding="utf-8") as f:
            json.dump(entry, f, ensure_ascii=False, default=str)  # one record per question, on one line

    def log(self, message):
        if self.echo:
            print(message, flush=True)
        self._log.write(message + "\n")
        self._log.flush()

    def finalize(self, question_ids):
        """Rewrite submission.jsonl in question order with one line per id (missing -> abstain)."""
        have = {r["id"]: r for r in self.records()}
        tmp = self.sub_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            for i in question_ids:
                f.write(json.dumps(have.get(i, {"id": i, "type": "abstain"}), ensure_ascii=False) + "\n")
        os.replace(tmp, self.sub_path)  # atomic: a run stopped mid-way never leaves a half-written file


def read_run_logs(run_dir):
    """Yield the per-question log entries written by JsonlResultSink."""
    d = os.path.join(run_dir, "logs")
    for fn in sorted(os.listdir(d)):
        with open(os.path.join(d, fn), encoding="utf-8") as f:
            yield json.load(f)
