"""Private-round generalisation: counted statuses per rulebook, new value formats, free-form mode, premise checks."""
import json

import pandas as pd
import pytest

from src.adapters.sandbox.fork_sandbox import ForkSandbox
from src.application.answer_checks import sanity_flags
from src.application.canonicalization import CanonicalizationService
from src.application.freeform import BusinessClassifier, FreeformLoaderService, free_problems
from src.application.question_answering import QuestionAnsweringService
from src.domain.business import VALID, Biz, returns_counted, set_counted_statuses
from src.domain.errors import Unanswerable
from src.domain.free_business import FreeBiz
from src.domain.parsing import parse_date, parse_money
from src.domain.periods import month, parse_lunar, set_calendar

PRIVATE_RB = "| Đơn tính | mỗi đơn đúng một trạng thái. Đơn tính là đơn không huỷ, gồm đơn trả hàng và đơn đang giao |"
PUBLIC_RB = "| Đơn tính vào doanh thu | đơn **không huỷ** và **không trả hàng**. Đơn đang giao vẫn tính |\n" \
            "| Đơn được tính vào nợ | đơn không huỷ; **đơn trả hàng vẫn tính** nếu còn nợ |"


@pytest.fixture(autouse=True)
def _restore_statuses():
    yield
    set_counted_statuses(PUBLIC_RB)


def test_counted_statuses_follow_the_rulebook():
    assert returns_counted(PRIVATE_RB) and not returns_counted(PUBLIC_RB) and not returns_counted("")
    o = pd.DataFrame({"order_id": ["1", "2", "3"], "order_date": pd.to_datetime(["2026-01-02"] * 3),
                      "status": ["hoàn thành", "trả hàng", "huỷ"]})
    li = pd.DataFrame({"order_id": ["1", "2", "3"], "product_name": ["A"] * 3, "qty": [1.0] * 3,
                       "amount": [10.0, 20.0, 40.0]})
    set_counted_statuses(PRIVATE_RB)
    assert "trả hàng" in VALID
    B = Biz({"orders": o, "lines": li}, "2026-02-01")
    assert len(B.orders_in(month(2026, 1))) == 2
    set_counted_statuses(PUBLIC_RB)
    assert len(Biz({"orders": o, "lines": li}, "2026-02-01").orders_in(month(2026, 1))) == 1


@pytest.mark.parametrize("text,value", [("3 củ 5 xị", 3_500_000), ("3 củ rưỡi", 3_500_000), ("6 lít 5", 650_000),
                                        ("2🍠9", 2_900_000), ("1m077", 1_077_000), ("50 cá", 50_000),
                                        ("120 cành", 120_000), ("1tr2", 1_200_000), ("305.000đ", 305_000)])
def test_informal_money(text, value):
    assert parse_money(text) == value


def test_new_date_formats_and_lunar_notes():
    assert parse_date("T1/25", 2026) == pd.Timestamp("2026-01-25")
    assert parse_date("Thứ ba, 01/07/2025") == pd.Timestamp("2025-07-01")
    assert parse_date("T6 02/01", 2026) == pd.Timestamp("2026-01-02")
    cal = pd.DataFrame({"date": pd.to_datetime(["2026-03-03", "2025-03-14", "2027-02-20"]),
                        "lunar_day": [15, 15, 15], "lunar_month": [1, 2, 1], "lunar_year": [2026, 2025, 2027],
                        "lunar_leap": [False, False, False]})
    set_calendar(cal)
    assert parse_lunar("giao rằm tháng Giêng", ref="2026-02-20") == pd.Timestamp("2026-03-03")
    assert parse_lunar("15/1 âm", ref="2026-02-20") == pd.Timestamp("2026-03-03")
    assert parse_lunar("giao 3/5", ref="2026-02-20") is pd.NaT


def _ledger():
    return {"transactions": pd.DataFrame({"date": pd.to_datetime(["2026-01-03", "2026-01-20", "2026-02-02"]),
                                          "person": ["Cô Ba", "Chú Tư", "Cô Ba"],
                                          "amount": [100.0, 250.0, 70.0]})}


def test_freebiz_periods_lookup_and_premise():
    B = FreeBiz(_ledger(), "2026-02-01")
    tx = B.transactions
    assert B.between(tx, "date", month(2026, 1))["amount"].sum() == 350
    with pytest.raises(Unanswerable):
        B.between(tx, "date", month(2024, 5))
    assert len(B.find(tx, "person", "co ba")) == 2
    with pytest.raises(Unanswerable, match="PREMISE"):
        B.require(B.find(tx, "person", "Bác Năm"), "Bác Năm")
    assert len(B.upto(tx, "date")) == 2  # the Feb 2nd row has not happened yet


def test_premise_unanswerable_is_not_flagged_as_lookup_failure():
    res = {"result": {"type": "unanswerable", "reason": "PREMISE: không tìm thấy lớp 7A4, chỉ có 7A1-7A3"}}
    assert max(s for s, _ in sanity_flags("lớp 7A4 có mấy em", res)) == 1
    res = {"result": {"type": "unanswerable", "reason": "không tìm thấy khách"}}
    assert max(s for s, _ in sanity_flags("khách A mua bao nhiêu", res)) == 3


FREE_LOADER = '''
def load(raw):
    df = table(raw, "so.csv", 0)
    df["date"] = date_series(df["Ngày"])
    df["amount"] = money_series(df["Tiền"])
    return {"transactions": df}
NOTES = "transactions: one row per spending"
'''


class FakeLLM:
    models = ["fake"]

    def __init__(self, replies):
        self.replies, self.prompts = replies, []

    def generate(self, prompt, system=None, temperature=0.2, models=None, tag="", json_mode=False):
        self.prompts.append((tag, prompt))
        for key, reply in self.replies.items():
            if tag.startswith(key):
                return (reply(prompt) if callable(reply) else reply), "fake"
        raise AssertionError(f"unexpected call {tag}")


class FakeRaw:
    def __init__(self, raw, readme=""):
        self.raw, self._readme = raw, readme

    def load_raw(self, biz_dir):
        return dict(self.raw)

    def readme(self, biz_dir):
        return self._readme


def _raw():
    return {"so.csv": pd.DataFrame([["Ngày", "Nội dung", "Tiền"], ["03/01/2026", "chợ", "1 củ 2 xị"],
                                    ["20/01/2026", "học phí", "3 củ"]])}


def test_classifier_and_free_loader_route_a_ledger_to_freebiz(tmp_path):
    llm = FakeLLM({"classify": '{"kind": "other", "industry": "sổ chi tiêu", "why": "ledger"}',
                   "free_loader:biz:0": f"```python\n{FREE_LOADER}\n```", "free_loader:biz:1": "KEEP"})
    src = FakeRaw(_raw())
    clf = BusinessClassifier(llm, src, str(tmp_path), log=lambda s: None)
    free = FreeformLoaderService(llm, src, str(tmp_path / "loaders"), log=lambda s: None)

    class NoCanon:
        def ensure(self, *a):
            raise AssertionError("a ledger must not get the canonical loader")

    canon = CanonicalizationService(NoCanon(), src, None, None, classifier=clf, free_loader=free, log=lambda s: None)
    B = canon.business("data/biz", "2026-02-01", "rulebook")
    assert isinstance(B, FreeBiz) and B.transactions["amount"].tolist() == [1_200_000, 3_000_000]
    assert "sổ chi tiêu" in B.notes
    assert json.load(open(tmp_path / "kinds" / "biz.json"))["kind"] == "other"
    n = len(llm.prompts)  # second time: classifier and loader both cached
    canon.business("data/biz", "2026-02-01", "rulebook")
    assert len(llm.prompts) == n


def test_failing_canonical_loader_falls_back_to_free_form(tmp_path):
    llm = FakeLLM({"classify": '{"kind": "sales"}', "free_loader:biz:0": f"```python\n{FREE_LOADER}\n```",
                   "free_loader:biz:1": "KEEP"})
    src = FakeRaw(_raw())

    class BrokenCanon:
        def ensure(self, *a):
            return "def load(raw):\n    raise ValueError('no orders here')\n"

    class Repo:
        def get_tables(self, *a):
            return None

    from src.adapters.sandbox.loader_runner import InProcessLoaderRunner
    canon = CanonicalizationService(BrokenCanon(), src, Repo(), InProcessLoaderRunner(),
                                    classifier=BusinessClassifier(llm, src, str(tmp_path), log=lambda s: None),
                                    free_loader=FreeformLoaderService(llm, src, str(tmp_path / "l"), log=lambda s: None),
                                    log=lambda s: None)
    assert isinstance(canon.business("data/biz", "2026-02-01"), FreeBiz)


def test_free_problems_flag_empty_and_unparsed_columns():
    probs = free_problems({"t": pd.DataFrame({"date": ["03/01/2026"], "x": [None]}), "e": pd.DataFrame()})
    assert any("not datetime64" in p for p in probs) and any("entirely empty" in p for p in probs)
    assert any("0 rows" in p for p in probs)


def test_answering_a_freebiz_uses_the_free_api_and_no_retail_examples():
    B = FreeBiz({"transactions": _ledger()["transactions"]}, "2026-02-01", notes="ledger")
    code = "tx = B.between(B.transactions, 'date', month(2026, 1))\nanswer('number', tx.amount.sum())"
    llm = FakeLLM({"batch": '```json\n' + json.dumps({"q1": code}) + '\n```', "review": '```json\n{}\n```'})
    qa = QuestionAnsweringService(llm, ForkSandbox(), log=lambda s: None)
    out = qa.solve(B, "", "rulebook", [{"id": "q1", "as_of_date": "2026-02-01", "question": "tháng 1 chi bao nhiêu"}],
                   examples_fn=lambda qs: [{"question": "x", "as_of_date": "2026-01-01", "code": "RETAIL"}])
    assert out["q1"]["record"] == {"id": "q1", "type": "number", "answer": 350}
    batch_prompt = next(p for t, p in llm.prompts if t.startswith("batch"))
    assert "NOT an order/item-line shop" in batch_prompt and "RETAIL" not in batch_prompt
