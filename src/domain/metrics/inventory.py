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
        if p.start > pd.Timestamp(2001, 1, 1):  # until(x) style periods start at 2000-01-01: no data-range check
            p = B.check_period(p)
        pu = pu[(pu.receipt_date.dt.normalize() >= p.start) & (pu.receipt_date.dt.normalize() <= p.end)]
    pu = pu.copy()
    pu["pkey"] = B._pkey(pu) if "product_name" in pu.columns or "product_code" in pu.columns else None
    return pu


def purchase_total(B, p, supplier=None):
    """Tiền nhập hàng: sum of receipt-line money of non-cancelled receipts dated in p."""
    pu = purchases_in(B, p)
    if "amount" not in pu.columns or (len(pu) and pu["amount"].isna().all()):
        raise Unanswerable("phiếu nhập không ghi tiền")
    if supplier is not None:
        pu = pu[pu.supplier.map(norm_key).isin(_supplier_keys(B, supplier))]
    return money(pu.amount.sum())


def _supplier_keys(B, supplier):
    keys = {norm_key(supplier)}
    if B.has("suppliers", "supplier_id", "supplier_name"):
        for i, n in zip(B.suppliers.supplier_id, B.suppliers.supplier_name):
            if norm_key(supplier) in (norm_key(i), norm_key(n)):
                keys |= {norm_key(i), norm_key(n)}
    return keys


def supplier_name(B, s):
    """Supplier display name for a value written on receipts (supplier code -> name via the suppliers table)."""
    if B.has("suppliers", "supplier_id", "supplier_name"):
        sp = B.suppliers
        m = sp[sp.supplier_id.astype(str).map(norm_key) == norm_key(s)]
        if len(m):
            return m.supplier_name.iloc[0]
    return s


def supplier_metric(B, p, by="receipts"):
    """Series supplier -> number of distinct non-cancelled receipts (by='receipts') or receipt money (by='amount')."""
    pu = purchases_in(B, p)
    if "supplier" not in pu.columns or pu["supplier"].isna().all():
        raise Unanswerable("phiếu nhập không ghi nhà cung cấp")
    pu = pu[pu.supplier.notna()]
    if by == "receipts":
        return pu.groupby("supplier").receipt_id.nunique()
    if "amount" not in pu.columns or pu["amount"].isna().all():
        raise Unanswerable("phiếu nhập không ghi tiền")
    return pu.groupby("supplier").amount.sum()


def main_supplier(B, p):
    """Nhà cung cấp chính: most non-cancelled receipts in p (ties by code/name). Returns the supplier name."""
    from .sales import rank
    return supplier_name(B, rank(supplier_metric(B, p, "receipts"), 1)[0])


def top_supplier(B, p):
    """Nhà cung cấp nhập nhiều (tiền) nhất: highest receipt money in p. Returns the supplier name."""
    from .sales import rank
    return supplier_name(B, rank(supplier_metric(B, p, "amount"), 1)[0])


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


# ---------------------------------------------------------------- base units
def base_units(B):
    """Series pkey -> normalized base unit (catalog base_unit; else the unit written with factor 1 on lines/units)."""
    out = {}
    if "lines" in B.t and "unit" in B.lines.columns:
        li = B.lines[B.lines.factor.fillna(1) == 1]
        for k, g in li.groupby("pkey"):
            u = g["unit"].dropna()
            if len(u):
                out[k] = norm_key(u.mode().iloc[0])
    if "units" in B.t and "unit" in B.units.columns and "factor" in B.units.columns:
        un = B.units[B.units.factor == 1]
        if len(un):
            keys = B._pkey(un)
            for k, u in zip(keys, un["unit"]):
                if isinstance(u, str):
                    out[k] = norm_key(u)
        if "base_unit" in B.units.columns:
            keys = B._pkey(B.units)
            for k, u in zip(keys, B.units["base_unit"]):
                if isinstance(u, str) and u.strip():
                    out[k] = norm_key(u)
    if B.has("products", "base_unit"):
        keys = B._pkey(B.products)
        for k, u in zip(keys, B.products["base_unit"]):
            if isinstance(u, str) and u.strip():
                out[k] = norm_key(u)
    return pd.Series(out, dtype=object)


def unit_qty(B, p, unit, group=None, products=None):
    """'Bán được bao nhiêu <đơn vị>': qty_base of valid sale lines of items whose BASE unit is `unit` (lines sold in
    bigger units included, items with another base unit excluded)."""
    li = B.lines_in(p, items_only=True)
    bu = base_units(B)
    keys = set(bu[bu == norm_key(unit)].index)
    if not keys:
        raise Unanswerable(f"không có mặt hàng có đơn vị cơ bản '{unit}'")
    if group is not None:
        keys &= B.products_in_group(group)
    if products is not None:
        keys &= set(products)
    return float(li[li.pkey.isin(keys)].qty_base.sum())


# ---------------------------------------------------------------- lots (pharmacy / expiry)
def lot_stock(B, x=None):
    """Lots received up to end of x with remaining base qty `rem` > 0. rem = qty_base_in - sold (lot_sales of
    orders placed up to x) + returned. Columns: lot_id, pkey, expiry, rem, unit_cost_base (+ lot columns)."""
    x = _d(x if x is not None else B.asof)
    if "lots" in B.t:
        lo = B.lots.copy()
    elif B.has("purchases", "lot_id", "expiry"):
        pu = purchases_in(B)
        lo = pu.rename(columns={"qty_base": "qty_base_in"}).copy()
        if "unit_cost" in lo.columns:
            lo["unit_cost_base"] = lo["unit_cost"] / lo.get("factor", 1.0)
        lo = lo.groupby("lot_id", as_index=False).agg({**{c: "first" for c in lo.columns if c not in ("lot_id", "qty_base_in")},
                                                         "qty_base_in": "sum"})
    else:
        raise Unanswerable("không có dữ liệu lô / hạn dùng")
    lo["lot_id"] = lo["lot_id"].astype(str)
    lo["expiry"] = pd.to_datetime(lo["expiry"]).dt.normalize()
    if "receipt_date" in lo.columns:
        lo = lo[pd.to_datetime(lo["receipt_date"]).dt.normalize() <= x]
    used = pd.Series(dtype=float)
    if "lot_sales" in B.t:
        ls = B.lot_sales.copy()
        ls["lot_id"] = ls["lot_id"].astype(str)
        od = B.orders.set_index("order_id").order_date
        ls = ls[ls["order_id"].astype(str).map(od) <= x]
        ret = ls["qty_base_returned"].fillna(0) if "qty_base_returned" in ls.columns else 0
        used = (ls["qty_base"].fillna(0) - ret).groupby(ls["lot_id"]).sum()
    elif "lots" in B.t and "qty_base_left" in lo.columns:
        used = lo.set_index("lot_id")["qty_base_in"] - lo.set_index("lot_id")["qty_base_left"]
    else:
        raise Unanswerable("không có dữ liệu bán theo lô")
    lo["rem"] = lo["qty_base_in"] - lo["lot_id"].map(used).fillna(0).values
    lo["pkey"] = B._pkey(lo)
    return lo[lo["rem"] > 1e-9]


def expiring_lots(B, n=None, start=None, end=None):
    """Lots still in stock today whose expiry is in [today, today+n] ('hết hạn trong N ngày tới'), or in
    [start, end] when given."""
    lo = lot_stock(B, B.asof)
    a = _d(start) if start is not None else B.asof
    b = _d(end) if end is not None else B.asof + pd.Timedelta(days=int(n))
    return lo[(lo.expiry >= a) & (lo.expiry <= b)]


def expiring_value(B, n=None, start=None, end=None):
    """Tiền vốn of expiring lots: remaining qty x the lot's own cost per base unit."""
    lo = expiring_lots(B, n, start, end)
    if "unit_cost_base" not in lo.columns or (len(lo) and lo["unit_cost_base"].isna().all()):
        raise Unanswerable("lô không ghi giá nhập")
    return money((lo.rem * lo.unit_cost_base).sum())


def expiring_products(B, n=None, start=None, end=None, names=True):
    """Items having an expiring lot, earliest expiry first, ties by code."""
    lo = expiring_lots(B, n, start, end)
    g = lo.groupby("pkey").expiry.min().reset_index()
    g["t"] = g.pkey.astype(str)
    keys = list(g.sort_values(["expiry", "t"]).pkey)
    return [B.product_name(k) for k in keys] if names else keys


def nearest_expiry(B, pkey):
    """Hạn của lô gần hết hạn nhất: among lots still in stock and not expired today, the earliest expiry
    ('YYYY-MM-DD')."""
    lo = lot_stock(B, B.asof)
    lo = lo[(lo.pkey == pkey) & (lo.expiry >= B.asof)]
    if lo.empty:
        raise Unanswerable("không còn lô tồn chưa hết hạn")
    return lo.expiry.min().strftime("%Y-%m-%d")
