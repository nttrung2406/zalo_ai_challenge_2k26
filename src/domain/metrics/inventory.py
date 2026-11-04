"""Purchases, stock, cost and price metrics (§5)."""
import pandas as pd

from ..business import VALID
from ..errors import Unanswerable
from ..numbers import money, pct_change
from ..parsing import norm_key
from ..periods import Period, _d, until


def purchases_in(B, p=None):
    if "purchases" not in B.t:
        raise Unanswerable("không có dữ liệu nhập hàng")
    pu = B.purchases
    pu = pu[pu.receipt_date.dt.normalize() <= B.asof]
    if "cancelled" in pu.columns:
        pu = pu[~pu.cancelled.fillna(False).astype(bool)]
    if p is not None:
        pu = pu[(pu.receipt_date.dt.normalize() >= p.start) & (pu.receipt_date.dt.normalize() <= p.end)]
    pu = pu.copy()
    pu["pkey"] = B._pkey(pu) if "product_name" in pu.columns or "product_code" in pu.columns else None
    return pu


def purchase_total(B, p):
    return money(purchases_in(B, p).amount.sum())


def avg_purchase_price(B, pkey, p, unit=None):
    """Weighted by quantity, in the purchase unit (or converted to `unit` when given)."""
    pu = purchases_in(B, p)
    pu = pu[pu.pkey == pkey]
    if pu.empty:
        raise Unanswerable("không có phiếu nhập mặt hàng này trong kỳ")
    if unit is not None and "factor" in pu.columns:
        f = unit_factor(B, pkey, unit)
        qty_u = pu.qty_base / f
        return money(pu.amount.sum() / qty_u.sum())
    return money(pu.amount.sum() / pu.qty.sum())


def unit_factor(B, pkey, unit):
    """Base units in one `unit` of product pkey (1 for base unit)."""
    u = norm_key(unit)
    if B.has("products", "base_unit"):
        p = B.products
        col = "product_code" if "product_code" in p.columns and not str(pkey).startswith("N:") else None
        r = p[p.product_code.astype(str) == str(pkey)] if col else p[("N:" + p.product_name.map(norm_key)) == pkey]
        if len(r) and norm_key(r.base_unit.iloc[0]) == u:
            return 1.0
    if "units" in B.t:
        un = B.units
        m = un["unit"].map(norm_key) == u
        if "product_code" in un.columns and not str(pkey).startswith("N:"):
            m &= un.product_code.astype(str) == str(pkey)
        elif "product_name" in un.columns:
            m &= ("N:" + un.product_name.map(norm_key)) == pkey
        if m.any():
            return float(un.loc[m, "factor"].iloc[0])
    if "lines" in B.t:
        li = B.lines[(B.lines.pkey == pkey) & (B.lines.unit.map(norm_key) == u)]
        if len(li):
            return float(li.factor.mode().iloc[0])
    return 1.0


def sold_qty_base(B, pkey=None, p=None):
    li = B.lines_in(p, items_only=True)
    if pkey is not None:
        li = li[li.pkey == pkey]
    return float(li.qty_base.sum())


def stock_at(B, x=None, pkey=None):
    """Stock (base units) at end of day x. Uses stock_moves ledger when present, else purchases - valid sales
    (+ snapshot alignment if a stock snapshot with as_of exists). Returns Series pkey->qty, or float if pkey given."""
    x = _d(x or B.asof)
    if "stock_moves" in B.t:
        mv = B.stock_moves.copy()
        mv["pkey"] = B._pkey(mv)
        mv = mv[pd.to_datetime(mv.time) < x + pd.Timedelta(days=1)]
        s = mv.groupby("pkey").qty_base.sum()
    else:
        pu = purchases_in(B, until(x))
        inn = pu.groupby("pkey").qty_base.sum()
        li = B.lines[(B.lines.order_date <= x) & B.lines.status.isin(VALID) & ~B.lines.is_fee]
        out = li.groupby("pkey").qty_base.sum()
        s = inn.sub(out, fill_value=0)
    if pkey is not None:
        return float(s.get(pkey, 0.0))
    return s


def big_unit_split(qty_base, factor):
    q = int(round(qty_base))
    f = int(round(factor))
    return [q // f, q % f]


def price_on(B, pkey, d):
    """Giá bán X ngày D: unit price per BASE unit, before line discount, on lines of orders placed on day d
    (all statuses, including cancelled/returned). Most frequent value if several."""
    li = B.lines
    li = li[(li.pkey == pkey) & (li.order_date == _d(d))]
    if li.empty or "unit_price" not in li.columns:
        raise Unanswerable("không có dòng bán mặt hàng này trong ngày")
    v = (li.unit_price / li.factor).round(2)
    return money(v.mode().sort_values().iloc[-1] if len(v.mode()) > 1 else v.mode().iloc[0])


def price_increase_dates(B, pkey):
    """Dates where the price-history price is higher than the previous price (Series date->new price)."""
    if "price_history" not in B.t:
        raise Unanswerable("không có lịch sử giá")
    ph = B.price_history.copy()
    ph["pkey"] = B._pkey(ph)
    ph = ph[ph.pkey == pkey].sort_values("start_date")
    inc = ph[ph.price > ph.price.shift(1)]
    return pd.Series(inc.price.values, index=pd.to_datetime(inc.start_date).dt.normalize())


def price_increase_effect(B, pkey, n, d=None, new_price=None):
    """Hiệu ứng tăng giá: % change of qty (base units, valid orders) in the n days from D (incl. D) vs the n days
    just before D. D = given date, else first increase to `new_price`, else the latest increase before today."""
    if d is None:
        inc = price_increase_dates(B, pkey)
        inc = inc[inc.index <= B.asof]
        if new_price is not None:
            inc = inc[(inc - new_price).abs() < 0.5]
        if inc.empty:
            raise Unanswerable("không tìm thấy lần tăng giá")
        d = inc.index[0] if new_price is not None else inc.index[-1]
    d = _d(d)
    after = Period(d, d + pd.Timedelta(days=n - 1))
    before = Period(d - pd.Timedelta(days=n), d - pd.Timedelta(days=1))
    qa = sold_qty_base(B, pkey, after)
    qb = sold_qty_base(B, pkey, before)
    return pct_change(qa, qb)


def unsold_products(B, p, names=True):
    """Mặt hàng ế: sold (valid orders) before p.start but not in p. Sorted by code."""
    p = B.check_period(p)
    li = B.lines[B.lines.status.isin(VALID) & ~B.lines.is_fee]
    before = set(li.loc[li.order_date < p.start, "pkey"])
    during = set(li.loc[(li.order_date >= p.start) & (li.order_date <= p.end), "pkey"])
    keys = sorted(before - during, key=str)
    return [B.product_name(k) for k in keys] if names else keys


def out_of_stock(B, x=None, names=True):
    """Goods (bought to resell) whose stock is 0 at the end of day x."""
    s = stock_at(B, x)
    if B.has("products", "is_goods"):
        goods = set(B._pkey(B.products[B.products.is_goods.fillna(True).astype(bool)]))
        s = s[s.index.isin(goods)]
        s = s.reindex(sorted(goods, key=str)).fillna(0)
    keys = sorted(s[s.round(6) <= 0].index, key=str)
    return [B.product_name(k) for k in keys] if names else keys


def inventory_value(B, x=None):
    """Giá trị hàng tồn: stock at end of x (>0 only) x catalog cost per base unit."""
    if not B.has("products", "cost_base"):
        raise Unanswerable("danh mục không có giá vốn")
    s = stock_at(B, x)
    s = s[s > 0]
    cost = pd.Series(B.products.cost_base.values, index=B._pkey(B.products).values)
    return money((s * cost.reindex(s.index)).sum())


def purchased_qty_base(B, pkey=None, p=None):
    pu = purchases_in(B, p)
    if pkey is not None:
        pu = pu[pu.pkey == pkey]
    return float(pu.qty_base.sum())
