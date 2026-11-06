"""Gross / net profit (§5 Lãi gộp, Lãi ròng một tháng)."""
import pandas as pd

from ..errors import Unanswerable
from ..numbers import money


def _gp_lines(B, p):
    li = B.lines_in(p)
    if "cost_unit" not in li.columns or B.lines["cost_unit"].isna().all():
        raise Unanswerable("không có giá vốn trên dòng bán")
    return li.assign(_gp=li["amount"] - li["qty"] * li["cost_unit"].fillna(0))


def gross_profit(B, p):
    """Lãi gộp: revenue (§1, valid orders, fee lines included) - sum(qty x cost_unit written on the sale line)."""
    return money(_gp_lines(B, p)["_gp"].sum())


def profit_by_product(B, p, group=None):
    """Series pkey -> gross profit (items only)."""
    li = _gp_lines(B, p)
    li = li[~li.is_fee]
    if group is not None:
        li = li[li.pkey.isin(B.products_in_group(group))]
    return li.groupby("pkey")["_gp"].sum()


def most_profitable(B, p, k=1, names=True, group=None):
    """Hàng lời nhất: highest total gross profit (ties by code). k=1 -> one name, else a list."""
    from .sales import product_tie, rank
    keys = rank(profit_by_product(B, p, group), k, tie=product_tie(B))
    out = [B.product_name(x) for x in keys] if names else keys
    return out[0] if k == 1 else out


def expenses_total(B, p, category=None):
    """Sum of the expense book in p (every category: repairs, equipment, ...)."""
    if "expenses" not in B.t:
        raise Unanswerable("không có sổ chi phí")
    e = B.expenses
    d = pd.to_datetime(e["date"]).dt.normalize()
    m = (d >= p.start) & (d <= p.end)
    if category is not None:
        from ..parsing import norm_key
        m &= e["category"].map(norm_key) == norm_key(category)
    return money(e.loc[m, "amount"].sum())


def net_profit(B, p):
    """Lãi ròng một tháng: gross_profit(month) - every expense recorded in that month."""
    p = B.check_period(p)
    return money(gross_profit(B, p) - expenses_total(B, p))
