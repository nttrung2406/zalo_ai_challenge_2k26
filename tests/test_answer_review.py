"""Stage B: sanity flags, the reviewer loop (fake LLM / fake sandbox), RAW injection, example-bank pruning."""
import json
import re
from types import SimpleNamespace

import pandas as pd
import pytest

from src.adapters.sandbox.fork_sandbox import ForkSandbox
from src.application.answer_checks import coerce_record, expected_shape, sanity_flags, severity
from src.application.examples import ExampleRetriever, bank_candidates, prune_program
from src.application.pipeline import answer_env
from src.application.question_answering import QuestionAnsweringService


# ----------------------------------------------------------------------------- deterministic checks
def test_expected_shape_cues():
    assert expected_shape("Tháng 6/25, tháng 7/25 hay tháng 8/25, tháng nào dthu cao nhất?") == {"type": "date",
                                                                                                "month": True}
    assert expected_shape("T9/2025 ngàynào dthu cao nhất?")["type"] == "date"
    assert expected_shape("Th4 dthu khách nhóm thân thiết chiếm mấy phần trăm?")["type"] == "percent"
    assert expected_shape("T6/2026 3 mặt hàng nào bán chạy nhất?") == {"type": "list", "k": 3}
    assert expected_shape("Tháng 8/2025 thợ Đoàn Bảo Phúc lãnh bao nhiêu tiền?") == {}  # '8/2025 thợ' is a date
    assert expected_shape("3 khách nào đang nợ nhiều nhất, mỗi người còn nợ bao nhiêu?")["type"] == "table"
    assert expected_shape("Dthu th5/2026, th6/2026, th7/2026 lần lượt bnhiu?")["list"] is True
    assert expected_shape("Dthu th1/2026, th2/2026, th3/2026 có tăng liên tục ko ha?")["type"] == "boolean"
    assert expected_shape("30 ngày gần nhất bán được bao nhiêu tiền") == {}


def test_flags():
    q = "Doanh thu tháng 7/2025 của Bia Heineken là bao nhiêu?"
    assert severity(sanity_flags(q, {"result": {"type": "number", "answer": 0}})) >= 2
    assert sanity_flags(q, {"result": {"type": "number", "answer": 3142000}}, scale=1e9) == []
    assert severity(sanity_flags(q, {"result": {"type": "number", "answer": 5e10}}, scale=1e9)) >= 2
    assert severity(sanity_flags(q, {"error": "KeyError: 'x'"})) == 3
    lookup = {"result": {"type": "unanswerable", "reason": "không tìm thấy mặt hàng 'Bia'"}}
    assert severity(sanity_flags(q, lookup)) == 3
    assert severity(sanity_flags("3 mặt hàng nào bán chạy nhất?", {"result": {"type": "list", "answer": []}})) == 3
    assert severity(sanity_flags("khách nào mua nhiều nhất?", {"result": {"type": "string", "answer": "C:to an"}})) == 3
    assert severity(sanity_flags("tháng nào cao nhất?", {"result": {"type": "string", "answer": "7/2025"}})) == 3
    # an undefined judgement word: answering is flagged, unanswerable is clean
    q2 = "Tháng 10/2025 khách nào khó tính nhất?"
    assert severity(sanity_flags(q2, {"result": {"type": "string", "answer": "An"}}, rulebook="# luật")) == 3
    assert sanity_flags(q2, {"result": {"type": "unanswerable", "reason": "không ghi"}}, rulebook="# luật") == []
    # ... unless this split's rulebook defines it
    assert sanity_flags(q2, {"result": {"type": "string", "answer": "An"}}, rulebook="Khách khó tính: ...") == []


def test_coerce_month():
    q = "So sánh 3/25, 4/25 và 5/25 xem tháng nào bán nhiều tiền nhất"
    assert coerce_record(q, {"type": "string", "answer": "5/25"}) == {"type": "date", "answer": "2025-05"}
    assert coerce_record(q, {"type": "date", "answer": "2025-05-01"})["answer"] == "2025-05"
    assert coerce_record(q, {"type": "string", "answer": "Th2"}) == {"type": "string", "answer": "Th2"}
    assert coerce_record("bao nhiêu?", {"type": "string", "answer": "5/25"})["type"] == "string"


# ----------------------------------------------------------------------------- reviewer loop
class FakeSandbox:
    """Code is a key into a table of canned results."""
    RESULTS = {"ZERO": {"result": {"type": "number", "answer": 0}},
               "GOOD": {"result": {"type": "number", "answer": 3142000}},
               "BOOM": {"error": "KeyError: 'amount'"},
               "MONTH": {"result": {"type": "string", "answer": "tháng 7/2025"}},
               "ABSTAIN": {"result": {"type": "abstain"}}}

    def __init__(self):
        self.envs = []

    def run(self, B, code, asof, timeout=60, env=None):
        self.envs.append(env)
        return dict(self.RESULTS[code.strip()])


class ScriptedLLM:
    models = ["fake"]

    def __init__(self, batch, reviews):
        self.batch, self.reviews, self.calls, self.prompts = batch, list(reviews), [], []

    def generate(self, prompt, system=None, temperature=0.2, models=None, tag="", json_mode=False):
        self.calls.append(tag)
        self.prompts.append(prompt)
        out = self.batch if tag.startswith("batch") else (self.reviews.pop(0) if self.reviews else {})
        return "```json\n" + json.dumps(out) + "\n```", "fake"


def _B():
    return SimpleNamespace(biz_id="biz_x", notes="", t={})


QS = [{"id": "q1", "as_of_date": "2025-08-01", "question": "Doanh thu tháng 7/2025 là bao nhiêu?"},
      {"id": "q2", "as_of_date": "2025-08-01", "question": "Số đơn tháng 7/2025 là bao nhiêu?"},
      {"id": "q3", "as_of_date": "2025-08-01", "question": "Tháng 6, 7 hay 8/2025, tháng nào doanh thu cao nhất?"}]


def test_reviewer_revises_flagged_and_keeps_better():
    llm = ScriptedLLM({"q1": "ZERO", "q2": "BOOM", "q3": "MONTH"},
                      [{"q1": "GOOD", "q2": "BOOM"}, {"q2": "GOOD"}])
    qa = QuestionAnsweringService(llm, FakeSandbox(), log=lambda m: None)
    out = qa.solve(_B(), "readme", "rules", QS)
    assert out["q1"]["record"] == {"id": "q1", "type": "number", "answer": 3142000}
    assert out["q2"]["record"]["answer"] == 3142000  # fixed in the second (error-only) round
    assert out["q3"]["record"] == {"id": "q3", "type": "date", "answer": "2025-07"}  # deterministic coercion
    assert llm.calls[0].startswith("batch") and llm.calls[1].startswith("review0") and llm.calls[2].startswith("review1")
    assert len(llm.calls) == 3
    assert "FLAGS (must be addressed):" in llm.prompts[1] and "result is 0" in llm.prompts[1]
    assert [h["stage"] for h in out["q1"]["history"]] == ["batch", "review0"]


def test_reviewer_keep_is_not_run():
    llm, sb = ScriptedLLM({"q1": "ZERO"}, [{"q1": "KEEP"}]), FakeSandbox()
    out = QuestionAnsweringService(llm, sb, log=lambda m: None).solve(_B(), "", "", QS[:1])
    assert out["q1"]["record"]["answer"] == 0 and len(sb.envs) == 1 and len(llm.calls) == 2


def test_reviewer_does_not_replace_clean_result_with_worse():
    llm = ScriptedLLM({"q1": "GOOD"}, [{"q1": "ZERO"}])
    out = QuestionAnsweringService(llm, FakeSandbox(), log=lambda m: None).solve(_B(), "", "", QS[:1])
    assert out["q1"]["record"]["answer"] == 3142000
    assert len(llm.calls) == 2  # no second round: nothing broken


def test_reviewer_abstain_replaces_only_suspicious():
    llm = ScriptedLLM({"q1": "ZERO", "q2": "GOOD"}, [{"q1": "ABSTAIN", "q2": "ABSTAIN"}])
    out = QuestionAnsweringService(llm, FakeSandbox(), log=lambda m: None).solve(_B(), "", "", QS[:2])
    assert out["q1"]["record"]["type"] == "abstain"
    assert out["q2"]["record"]["answer"] == 3142000


def test_review_can_be_disabled_and_env_is_forwarded():
    llm, sb = ScriptedLLM({"q1": "ZERO"}, []), FakeSandbox()
    env = {"RAW": {}}
    QuestionAnsweringService(llm, sb, log=lambda m: None, review=False).solve(_B(), "", "", QS[:1], env=env)
    assert llm.calls == ["batch:biz_x"] and sb.envs == [env]


# ----------------------------------------------------------------------------- RAW injection
def test_raw_env_in_fork_sandbox():
    raw = {"sales.csv": pd.DataFrame([["order", "amount"], ["O1", "100.000đ"], ["O2", "50k"]])}
    env = answer_env(raw, "toy readme")
    with pytest.raises(TypeError):
        env["RAW"]["x"] = 1  # read-only mapping
    B = SimpleNamespace(asof=None)
    code = ("df = table(RAW, 'sales.csv', 0)\nprint('rows', len(df))\n"
            "answer('number', float(money_series(df['amount']).sum()) if 'toy' in README else -1)")
    res = ForkSandbox().run(B, code, "2026-01-01", env=env)
    assert res["result"] == {"type": "number", "answer": 150000}
    assert "rows 2" in res["stdout"]
    res = ForkSandbox().run(B, "answer('number', len(RAW))", "2026-01-01")
    assert "error" in res  # RAW only exists when injected


# ----------------------------------------------------------------------------- example bank
def test_prune_program_drops_unused_helpers_patches_and_file_access():
    code = ("B.t['lines'] = B.t['lines'].drop_duplicates()\n_li = B.t['lines']\n_li.loc[0, 'qty'] = 2\n"
            "def used(p):\n    return revenue(B, p)\ndef unused():\n    return 1\n"
            "answer('number', used(month(2025, 1)))")
    out = prune_program(code)
    assert "def used" in out and "unused" not in out and "B.t" not in out and "_li" not in out
    assert prune_program("x = pd.read_excel('/home/a.xlsx')\nanswer('number', 1)") is None
    assert prune_program("def f():\n    return 1") is None
    qs = {"q": {"id": "q", "business_id": "b", "question": "dthu?", "as_of_date": "2025-01-01"}}
    items = bank_candidates({"q": "answer('number', 1)"}, qs, {"q": {"id": "q", "type": "number", "answer": 1}})
    assert items[0]["code"] == "answer('number', 1)" and items[0]["type"] == "number"


def test_retriever_normalizes_teencode_and_excludes_same_biz():
    items = [{"business_id": "a", "question": "Doanh thu tháng 3/2025 là bao nhiêu?", "code": "answer('number', 1)",
              "as_of_date": "x"},
             {"business_id": "b", "question": "Doanh thu tháng 4/2025 là bao nhiêu?", "code": "answer('number', 2)",
              "as_of_date": "x"},
             {"business_id": "c", "question": "Khách nào nợ nhiều nhất?", "code": "answer('string', 'x')",
              "as_of_date": "x"}]
    r = ExampleRetriever(items)
    got = r.get([{"question": "dthu th3/2025 bnhiu z?"}], exclude_biz="a", k_per_q=1)
    assert [e["business_id"] for e in got] == ["b"]
    assert all(e["business_id"] != "a" for e in r.get([{"question": "doanh thu"}], exclude_biz="a"))
    assert re.search("doanh", " ".join(r._tok("dthu")))


# ----------------------------------------------------------------------------- voting
class VotingLLM(ScriptedLLM):
    """Voter 0 (models=None) writes ZERO for q1; the other voters write GOOD."""

    def generate(self, prompt, system=None, temperature=0.2, models=None, tag="", json_mode=False):
        if tag.startswith("batch"):
            self.calls.append(tag)
            code = "ZERO" if models is None else "GOOD"
            return "```json\n" + json.dumps({"q1": code, "q2": "GOOD"}) + "\n```", "fake"
        return super().generate(prompt, system, temperature, models, tag, json_mode)


def test_majority_vote_and_disagreement_shown_to_reviewer():
    llm = VotingLLM({}, [{}])
    qa = QuestionAnsweringService(llm, FakeSandbox(), log=lambda *_: None, voters=[None, ["b"], ["c"]])
    out = qa.solve(_B(), "", "", QS[:2])
    assert out["q1"]["record"]["answer"] == 3142000  # 2 of 3 voters
    assert sum(c.startswith("batch") for c in llm.calls) == 3
    review = llm.prompts[-1]
    assert "ALT 1" in review and "voters disagree: 2/3" in review
    assert "ALT" not in review.split("## q2")[1]  # unanimous: nothing to compare
