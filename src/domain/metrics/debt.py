"""Customer debt metrics (§4)."""
import pandas as pd

from ..errors import Unanswerable
from ..numbers import money
from ..parsing import norm_key
from ..periods import _d


def _debt_orders(B):
    o = B.orders
    o = o[(o.status != "huỷ") & (o.order_date <= B.asof)]
    if "payment_method" in o.columns:
        o = o[~o.payment_method.isin(["cod", "sàn tmđt"])]
    if "channel" in o.columns:
        o = o[~o.channel.astype(str).map(norm_key).str.contains("san|tmdt|shopee|lazada|tiki|tiktok", regex=True)]
    return o


def _payable(o):
    if "total_payable" in o.columns:
        return o.set_index("order_id")["total_payable"]
    raise Unanswerable("không có số tiền khách phải trả")


def paid_until(B, x, orders=None):
    """Series order_id -> amount paid up to end of day x."""
    x = _d(x)
    o = orders if orders is not None else _debt_orders(B)
    paid = pd.Series(0.0, index=o.order_id.values)
    if "paid_at_purchase" in o.columns:
        paid = paid.add(o.set_index("order_id")["paid_at_purchase"].where(o.set_index("order_id").order_date <= x, 0).fillna(0), fill_value=0)
    if "payments" in B.t:
        pay = B.payments
        pay = pay[pd.to_datetime(pay.pay_time).dt.normalize() <= x]
        paid = paid.add(pay.groupby(pay.order_id.astype(str))["amount"].sum().reindex(paid.index).fillna(0), fill_value=0)
    return paid


def debt_by_order(B, x=None):
    """Series order_id -> remaining debt (>0 only) at end of day x (default today)."""
    x = _d(x or B.asof)
    o = _debt_orders(B)
    o = o[o.order_date <= x]
    rem = _payable(o).reindex(o.order_id) - paid_until(B, x, o).reindex(o.order_id).fillna(0)
    rem = rem.round(6)
    return rem[rem > 0.5]


def total_debt(B, x=None):
    return money(debt_by_order(B, x).sum())


def debt_by_customer(B, x=None):
    d = debt_by_order(B, x)
    ck = B.orders.set_index("order_id").ckey.reindex(d.index)
    d = d[ck.notna()]
    return d.groupby(ck[ck.notna()]).sum()


def debt_age(B, x=None):
    """Series order_id -> age in days from order date to x, for orders still in debt."""
    x = _d(x or B.asof)
    d = debt_by_order(B, x)
    od = B.orders.set_index("order_id").order_date.reindex(d.index)
    return (x - od).dt.days


def _credit_orders(B):
    o = B.orders
    o = o[(o.status != "huỷ") & (o.order_date <= B.asof)]
    if "payment_method" not in o.columns:
        raise Unanswerable("không có hình thức thanh toán")
    return o[o.payment_method.isin(["ghi nợ", "trả góp"])]


def new_debt(B, p, customer=None):
    """Nợ thêm: unpaid part (end of purchase day) of credit orders placed in p."""
    p = B.check_period(p)
    o = _credit_orders(B)
    o = o[(o.order_date >= p.start) & (o.order_date <= p.end)]
    if customer is not None:
        o = o[o.ckey == customer]
    tot = 0.0
    for d, g in o.groupby("order_date"):
        tot += (_payable(g).reindex(g.order_id) - paid_until(B, d, g).reindex(g.order_id).fillna(0)).clip(lower=0).sum()
    return money(tot)


def repayments(B, p, customer=None):
    """Trả nợ / thu nợ: payments dated in p, after the purchase day, of credit orders."""
    p = B.check_period(p)
    o = _credit_orders(B)
    if customer is not None:
        o = o[o.ckey == customer]
    if "payments" not in B.t:
        raise Unanswerable("không có dữ liệu thanh toán")
    pay = B.payments.copy()
    pay["order_id"] = pay.order_id.astype(str)
    pay["d"] = pd.to_datetime(pay.pay_time).dt.normalize()
    pay = pay[pay.order_id.isin(o.order_id)]
    pay = pay.merge(o[["order_id", "order_date"]], on="order_id")
    pay = pay[(pay.d > pay.order_date) & (pay.d >= p.start) & (pay.d <= p.end) & (pay.d <= B.asof)]
    return money(pay.amount.sum())
