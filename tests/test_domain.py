import pandas as pd

from src.domain.numbers import pct_change, round_half_up
from src.domain.parsing import parse_date, parse_money, split_phone
from src.domain.periods import last_week, prev_month_same_days, this_month
from src.domain.scoring import score_one


def test_parse_money_formats():
    cases = {"305.000đ": 305000, "1,01tr": 1010000, "19tr990": 19990000, "120k": 120000, "92,286.0000": 92286,
             "-10.000đ": -10000, "22,000": 22000, "2 triệu": 2e6}
    for s, v in cases.items():
        assert parse_money(s) == v, s


def test_parse_date_formats():
    assert parse_date("1 thg 5 2025") == pd.Timestamp(2025, 5, 1)
    assert parse_date(45778) == pd.Timestamp(2025, 5, 1)
    assert parse_date("1/5", 2025) == pd.Timestamp(2025, 5, 1)
    assert split_phone("Triệu Linh An - 0327 988 481") == ("Triệu Linh An", "0327988481")


def test_periods_and_rounding():
    assert (last_week("2026-03-04").start, last_week("2026-03-04").end) == (pd.Timestamp(2026, 2, 23), pd.Timestamp(2026, 3, 1))
    p = prev_month_same_days("2026-03-31")
    assert p.end == pd.Timestamp(2026, 2, 28) and this_month("2026-03-31").days == 31
    assert round_half_up(2.345, 2) == 2.35 and pct_change(90, 100) == -10.0


def test_scoring():
    ref = {"id": "q", "type": "string", "answer": "Sting dâu 330ml", "alias": ["SP0042"]}
    assert score_one(ref, {"type": "string", "answer": "sting dâu (330ml)"}) == 1
    assert score_one(ref, {"type": "string", "answer": "sp0042"}) == 1
    assert score_one(ref, {"type": "string", "answer": "Sting dầu 330ml"}) == -1
    assert score_one(ref, {"type": "abstain"}) == 0
