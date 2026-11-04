"""End-to-end wiring test of the hexagon with a fake LLM adapter (no network)."""
import json
import re

from src.adapters.output.jsonl_sink import JsonlResultSink
from src.adapters.sandbox.fork_sandbox import ForkSandbox
from src.adapters.sandbox.loader_runner import InProcessLoaderRunner
from src.adapters.storage.loader_repo import FileLoaderRepository
from src.adapters.storage.split_dir import DirectorySplit
from src.application.canonicalization import CanonicalizationService
from src.application.examples import ExampleRetriever
from src.application.loader_generation import LoaderGenerationService
from src.application.pipeline import RunSplit
from src.application.question_answering import QuestionAnsweringService

LOADER = '''
def load(raw):
    df = table(raw, "sales.csv", 0)
    orders = df.groupby("order").agg(order_date=("date", "first"), status=("status", "first")).reset_index()
    orders = orders.rename(columns={"order": "order_id"})
    orders["order_date"] = date_series(orders["order_date"])
    lines = df.rename(columns={"order": "order_id", "item": "product_name"})
    lines["qty"] = number_series(lines["qty"])
    lines["amount"] = money_series(lines["amount"])
    return {"orders": orders, "lines": lines[["order_id", "product_name", "qty", "amount"]]}
NOTES = "toy shop"
'''


class FakeLLM:
    models = ["fake"]

    def __init__(self):
        self.calls = []

    def generate(self, prompt, system=None, temperature=0.2, models=None, tag="", json_mode=False):
        self.calls.append(tag)
        if tag.startswith("loader"):
            return f"```python\n{LOADER}\n```", "fake"
        ids = re.findall(r'"id": "([^"]+)"', prompt if isinstance(prompt, str) else prompt[-1]["text"])
        code = "answer('number', revenue(B, month(2026, 1)))"
        return "```json\n" + json.dumps({i: code for i in ids}) + "\n```", "fake"


class FakeRaw:
    def __init__(self, raw):
        self.raw = raw

    def load_raw(self, biz_dir):
        return self.raw

    def readme(self, biz_dir):
        return "toy"


def test_pipeline_end_to_end(tmp_path):
    import pandas as pd
    split = tmp_path / "split"
    (split / "data" / "biz_x").mkdir(parents=True)
    (split / "rulebook.md").write_text("rules")
    pd.DataFrame({"date": ["2026-01-01"], "weekday": [4], "lunar_day": [13], "lunar_month": [11], "lunar_year": [2025],
                  "lunar_leap": [False], "holiday": [""]}).to_csv(split / "calendar.csv", index=False)
    (split / "questions.jsonl").write_text(json.dumps({"id": "q1", "business_id": "biz_x", "question": "dthu th1/2026",
                                                       "as_of_date": "2026-02-01"}) + "\n")
    (split / "answers.jsonl").write_text(json.dumps({"id": "q1", "type": "number", "answer": 150000}) + "\n")
    raw = {"sales.csv": pd.DataFrame([["order", "date", "status", "item", "qty", "amount"],
                                      ["O1", "01/01/2026", "hoàn thành", "A", "1", "100.000đ"],
                                      ["O1", "01/01/2026", "hoàn thành", "B", "1", "50k"],
                                      ["O2", "02/01/2026", "huỷ", "A", "1", "100.000đ"]])}
    llm, raw_src, runner = FakeLLM(), FakeRaw(raw), InProcessLoaderRunner()
    repo = FileLoaderRepository(str(tmp_path / "loaders"), str(tmp_path))
    gen = LoaderGenerationService(llm, raw_src, repo, runner, log=lambda m: None, max_rounds=1)
    canon = CanonicalizationService(gen, raw_src, repo, runner)
    sink = JsonlResultSink(str(tmp_path / "out"), echo=False)
    qa = QuestionAnsweringService(llm, ForkSandbox(), log=sink.log)
    RunSplit(DirectorySplit(str(split)), canon, qa, sink, ExampleRetriever([]))()
    assert sink.records() == [{"id": "q1", "type": "number", "answer": 150000}]
    assert json.load(open(tmp_path / "out" / "logs" / "q1.json"))["score"] == 1
