"""ResultSink adapter: appends to <out>/submission.jsonl, one JSON log per question in <out>/logs/, run.log."""
import json
import os

from ..storage.jsonl import load_jsonl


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
        return load_jsonl(self.sub_path) if os.path.exists(self.sub_path) else []

    def write(self, question, record, code, history, elapsed, ref=None, score=None):
        with open(self.sub_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        entry = {"id": question["id"], "business_id": question["business_id"], "question": question["question"],
                 "as_of_date": question["as_of_date"], "final": record, "elapsed_sec": round(elapsed, 2),
                 "code": code, "history": history}
        if ref is not None:
            entry["ref"] = ref
            entry["score"] = score
        with open(os.path.join(self.out_dir, "logs", f"{question['id']}.json"), "w", encoding="utf-8") as f:
            json.dump(entry, f, ensure_ascii=False, indent=1, default=str)

    def log(self, message):
        if self.echo:
            print(message, flush=True)
        self._log.write(message + "\n")
        self._log.flush()

    def finalize(self, question_ids):
        """Rewrite submission.jsonl in question order with one line per id (missing -> abstain)."""
        have = {r["id"]: r for r in self.records()}
        with open(self.sub_path, "w", encoding="utf-8") as f:
            for i in question_ids:
                f.write(json.dumps(have.get(i, {"id": i, "type": "abstain"}), ensure_ascii=False) + "\n")


def read_run_logs(run_dir):
    """Yield the per-question log entries written by JsonlResultSink."""
    d = os.path.join(run_dir, "logs")
    for fn in sorted(os.listdir(d)):
        with open(os.path.join(d, fn), encoding="utf-8") as f:
            yield json.load(f)
