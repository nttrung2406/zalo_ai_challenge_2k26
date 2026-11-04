"""Sales metrics: revenue, orders, rankings, customers, staff (§1, §3)."""
import pandas as pd

from ..errors import Unanswerable
from ..numbers import money, pct
from ..parsing import norm_key


def _shift(o, shift):
    if shift is None:
        return o
    if "order_time" not in o.columns:
        raise Unanswerable("không có giờ tạo đơn")
    h = o["order_time"].dt.hour
    if shift == "sáng":
        return o[(h >= 6) & (h < 14)]
    if shift == "chiều":
        return o[(h >= 14) & (h < 22)]
    raise ValueError(shift)


def revenue(B, p=None, products=None, group=None, customer=None, staff=None, payment=None, channel=None,
            shift=None, order_filter=None, line_filter=None, customer_group=None):
    """Revenue (§1): sum of line amounts of valid orders. Optional filters:
    products: iterable of pkeys; group: group name; customer: ckey; staff: staff value (name or id);
    payment: payment_method value; channel: channel value; shift: 'sáng'|'chiều';
    order_filter / line_filter: callables df->bool mask."""
    o = B.orders_in(p)
    if customer is not None:
        o = o[o.ckey == customer]
    if staff is not None:
        o = o[_match_staff(o, staff)]
    if payment is not None:
        o = o[o.payment_method == payment]
    if channel is not None:
        o = o[o.channel.map(norm_key) == norm_key(channel)]
    if customer_group is not None:
        o = o[_customer_group(B, o) == norm_key(customer_group)]
    o = _shift(o, shift)
    if order_filter is not None:
        o = o[order_filter(o)]
    if products is None and group is None and line_filter is None:
        return float(B.order_revenue(p).reindex(o.order_id).sum())
    li = B.lines_in(p)
    li = li[li.order_id.isin(o.order_id)]
    if group is not None:
        li = li[li.pkey.isin(B.products_in_group(group))]
    if products is not None:
        li = li[li.pkey.isin(set(products))]
    if line_filter is not None:
        li = li[line_filter(li)]
    return float(li["amount"].sum())


def _customer_group(B, o):
    """Normalized customer group per order (walk-ins: no group). Uses orders.customer_group else customers table."""
    if "customer_group" in o.columns:
        g = o["customer_group"]
    elif B.has("customers", "customer_id", "group"):
        g = o["ckey"].map(B.customers.assign(customer_id=B.customers.customer_id.astype(str)).set_index("customer_id")["group"])
    else:
        raise Unanswerable("không có nhóm khách")
    return g.where(o["ckey"].notna()).map(lambda v: norm_key(v) if isinstance(v, str) else None)


def _match_staff(o, staff):
    s = norm_key(staff)
    m = pd.Series(False, index=o.index)
    for c in ("staff", "staff_id"):
        if c in o.columns:
            m |= o[c].map(norm_key) == s
    return m


def order_count(B, p=None, **kw):
    o = B.orders_in(p)
    if kw.get("customer") is not None:
        o = o[o.ckey == kw["customer"]]
    if kw.get("staff") is not None:
        o = o[_match_staff(o, kw["staff"])]
    if kw.get("payment") is not None:
        o = o[o.payment_method == kw["payment"]]
    o = _shift(o, kw.get("shift"))
    if kw.get("products") is not None:
        li = B.lines_in(p)
        o = o[o.order_id.isin(li.loc[li.pkey.isin(set(kw["products"])), "order_id"])]
    return int(o.order_id.nunique())


def avg_order_value(B, p=None, **kw):
    n = order_count(B, p, **kw)
    if n == 0:
        raise Unanswerable("không có đơn")
    return money(revenue(B, p, **kw) / n)


def cancel_rate(B, p):
    o = B.orders_in(p, valid=False)
    if len(o) == 0:
        raise Unanswerable("không có đơn")
    return pct((o.status == "huỷ").sum(), len(o))


def cancelled_count(B, p):
    o = B.orders_in(p, valid=False)
    return int((o.status == "huỷ").sum())


def daily_revenue(B, p):
    """Series date -> revenue for every day with valid orders in p."""
    o = B.orders_in(p)
    r = B.order_revenue(p)
    return r.groupby(o.set_index("order_id").order_date.reindex(r.index).values).sum().sort_index()


def monthly_revenue(B, p):
    d = daily_revenue(B, p)
    return d.groupby(pd.to_datetime(d.index).to_period("M")).sum()


def rank(series, k=None, ascending=False):
    """Sort a Series (index = codes/keys) by value desc (default), ties broken by key ascending. Return top-k index."""
    df = pd.DataFrame({"k": series.index.astype(str), "v": series.values, "orig": series.index})
    df = df.sort_values(["v", "k"], ascending=[ascending, True], kind="mergesort")
    idx = list(df["orig"])
    return idx[:k] if k else idx


def product_qty(B, p=None, by="qty_base", group=None):
    """Series pkey -> metric over valid orders, items only. by: 'qty_base' (bán chạy), 'amount' (doanh thu),
    'orders' (number of distinct orders containing the item), 'profit' (gross profit)."""
    li = B.lines_in(p, items_only=True)
    if group is not None:
        li = li[li.pkey.isin(B.products_in_group(group))]
    if by == "orders":
        return li.groupby("pkey")["order_id"].nunique()
    if by == "profit":
        if "cost_unit" not in li.columns or li["cost_unit"].isna().all():
            raise Unanswerable("không có giá vốn trên dòng bán")
        li = li.assign(_gp=li["amount"] - li["qty"] * li["cost_unit"])
        return li.groupby("pkey")["_gp"].sum()
    return li.groupby("pkey")[by].sum()


def top_products(B, p=None, k=None, by="qty_base", ascending=False, group=None, names=True):
    s = product_qty(B, p, by=by, group=group)
    keys = rank(s, k, ascending=ascending)
    return [B.product_name(x) for x in keys] if names else keys


def customer_metric(B, p=None, by="revenue"):
    """Series ckey -> metric over valid orders (walk-ins excluded). by: revenue | orders | days | aov | cancelled"""
    if by == "cancelled":
        o = B.orders_in(p, valid=False)
        o = o[o.ckey.notna()]
        return (o.status == "huỷ").groupby(o.ckey).sum()
    o = B.orders_in(p)
    o = o[o.ckey.notna()]
    if by == "orders":
        return o.groupby("ckey").order_id.nunique()
    if by == "days":
        return o.groupby("ckey").order_date.nunique()
    r = B.order_revenue(p).reindex(o.order_id).values
    s = pd.Series(r, index=o.ckey.values).groupby(level=0).sum()
    if by == "aov":
        n = o.groupby("ckey").order_id.nunique()
        return (s / n).map(money)
    return s


def top_customers(B, p=None, k=None, by="revenue", names=True, min_orders=None):
    s = customer_metric(B, p, by=by)
    if min_orders:
        n = customer_metric(B, p, by="orders")
        s = s[n.reindex(s.index).fillna(0) >= min_orders]
    keys = rank(s, k)
    return [B.customer_name(x) for x in keys] if names else keys


def customers_bought(B, p):
    o = B.orders_in(p)
    return set(o.ckey.dropna())


def staff_metric(B, p=None, by="revenue"):
    o = B.orders_in(p)
    col = "staff" if "staff" in o.columns else "staff_id"
    if col not in o.columns:
        raise Unanswerable("không có cột nhân viên")
    if by == "orders":
        return o.groupby(col).order_id.nunique()
    if by == "days":
        return o.groupby(col).order_date.nunique()
    r = B.order_revenue(p).reindex(o.order_id).values
    return pd.Series(r, index=o[col].values).groupby(level=0).sum()
