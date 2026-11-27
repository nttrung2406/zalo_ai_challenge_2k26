"""private_test_v2 rulebook: returned orders dropped again, plus the new time rules (dịp lễ, mùa, xu hướng 3 tháng)."""
import pathlib

import pandas as pd
import pytest

from src.domain import rules
from src.domain.business import returns_counted, set_counted_statuses
from src.domain.periods import days_before, dry_season, holiday, rainy_season, trend_months

V2_RB = pathlib.Path(__file__).resolve().parents[1] / "private_test_v2" / "rulebook.md"


@pytest.mark.skipif(not V2_RB.exists(), reason="private_test_v2 not present")
def test_v2_rulebook_drops_returned_orders():
    rb = V2_RB.read_text(encoding="utf-8")
    assert not returns_counted(rb)
    assert set_counted_statuses(rb) == ["hoàn thành", "đang giao"]


def test_holiday_window_and_days_before():
    p = holiday(2026, 3, 8)  # rulebook example: 05/03/2026 .. 08/03/2026, 4 days
    assert (p.start, p.end, p.days) == (pd.Timestamp("2026-03-05"), pd.Timestamp("2026-03-08"), 4)
    b = days_before(p, 7)
    assert (b.start, b.end, b.days) == (pd.Timestamp("2026-02-26"), pd.Timestamp("2026-03-04"), 7)


def test_seasons():
    r = rainy_season(2025)
    assert (r.start, r.end) == (pd.Timestamp("2025-05-01"), pd.Timestamp("2025-11-30"))
    d = dry_season(2026)
    assert (d.start, d.end, d.days) == (pd.Timestamp("2025-12-01"), pd.Timestamp("2026-04-30"), 151)


def test_trend_months_cross_year():
    ms = trend_months(2026, 2)
    assert [(p.start.month, p.start.year) for p in ms] == [(12, 2025), (1, 2026), (2, 2026)]
    assert ms[-1].end == pd.Timestamp("2026-02-28")


def test_new_helpers_reach_answer_programs():
    ns = rules.answer_namespace(object(), lambda *a: None)
    for n in ("holiday", "days_before", "rainy_season", "dry_season", "trend_months"):
        assert callable(ns[n])
