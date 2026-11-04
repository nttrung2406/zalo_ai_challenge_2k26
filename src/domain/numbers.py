"""Rounding and percentage rules (rulebook §9)."""
import math
from decimal import ROUND_HALF_UP, Decimal

from .errors import Unanswerable


def round_half_up(x, nd=0):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return x
    q = Decimal(1).scaleb(-nd)
    v = Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP)
    return int(v) if nd == 0 else float(v)


def money(x):
    """Round a money amount to whole đồng (half up)."""
    return round_half_up(x, 0)


def pct(part, whole):
    """part/whole*100 rounded to 2 decimals. whole==0 -> Unanswerable."""
    if whole == 0 or whole is None or (isinstance(whole, float) and math.isnan(whole)):
        raise Unanswerable("mẫu số bằng 0")
    return round_half_up(part / whole * 100, 2)


def pct_change(cur, base):
    """(cur - base) / base * 100, 2 decimals; negative when decreasing."""
    if base == 0:
        raise Unanswerable("kỳ so sánh bằng 0")
    return round_half_up((cur - base) / base * 100, 2)
