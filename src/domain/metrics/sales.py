"""Sales metrics: revenue, orders, rankings, customers, staff (§1, §3)."""
import re

import pandas as pd

from ..errors import Unanswerable
from ..numbers import money, pct, round_half_up
from ..parsing import norm_key, split_phone
from ..periods import weekday_count


def has_time_of_day(o):
    """True when orders.order_time exists and is not always midnight."""
    if "order_time" not in o.columns:
        return False
    t = pd.to_datetime(o["order_time"]).dropna()
    return bool(len(t)) and bool(((t.dt.hour != 0) | (t.dt.minute != 0) | (t.dt.second != 0)).any())


def _shift(o, shift, B=None):
    if shift is None:
        return o
    ref = B.orders if B is not None else o
    if not has_time_of_day(ref):
        raise Unanswerable("không có giờ tạo đơn")
    h = pd.to_datetime(o["order_time"]).dt.hour
    s = norm_key(shift)
    if s in ("sang", "ca sang", "morning"):
        return o[(h >= 6) & (h < 14)]
    if s in ("chieu", "ca chieu", "afternoon"):
        return o[(h >= 14) & (h < 22)]
    raise ValueError(shift)


def filter_orders(B, p=None, customer=None, staff=None, payment=None, channel=None, shift=None, order_filter=None,
                  customer_group=None, valid=True):
    """Orders of p (valid by default) after the order-level filters shared by revenue/order_count/aov."""
    o = B.orders_in(p, valid=valid)
    if customer is not None:
        o = o[o.ckey == customer]
    if staff is not None:
        o = o[_match_staff(B, o, staff)]
    if payment is not None:
        if "payment_method" not in o.columns:
            raise Unanswerable("không có hình thức thanh toán")
        o = o[o.payment_method == payment]
    if channel is not None:
        if "channel" not in o.columns:
            raise Unanswerable("không có kênh bán")
        o = o[o.channel.map(norm_key) == norm_key(channel)]
    if customer_group is not None:
        o = o[_customer_group(B, o) == norm_key(customer_group)]
    o = _shift(o, shift, B)
    if order_filter is not None:
        o = o[order_filter(o)]
    return o


def _filter_lines(B, p, o, products=None, group=None, line_filter=None):
    li = B.lines_in(p)
    li = li[li.order_id.isin(o.order_id)]
    if group is not None:
        li = li[li.pkey.isin(B.products_in_group(group))]
    if products is not None:
        li = li[li.pkey.isin(set(products) if not isinstance(products, str) else {products})]
    if line_filter is not None:
        li = li[line_filter(li)]
    return li


def revenue(B, p=None, products=None, group=None, customer=None, staff=None, payment=None, channel=None,
            shift=None, order_filter=None, line_filter=None, customer_group=None):
    """Revenue (§1): sum of line amounts of valid orders. Optional filters:
    products: iterable of pkeys; group: group name; customer: ckey; staff: staff value (name, id or alias);
    payment: payment_method value; channel: channel value; shift: 'sáng'|'chiều'; customer_group: group name;
    order_filter / line_filter: callables df->bool mask."""
    o = filter_orders(B, p, customer, staff, payment, channel, shift, order_filter, customer_group)
    if products is None and group is None and line_filter is None:
        return float(B.order_revenue(p).reindex(o.order_id).fillna(0).sum())
    return float(_filter_lines(B, p, o, products, group, line_filter)["amount"].sum())


def _customer_group(B, o):
    """Normalized customer group per order (walk-ins: no group). Uses orders.customer_group when it has values, else
    the customers table (by customer code, or by normalized name for shops without codes)."""
    g = None
    if "customer_group" in o.columns and B.orders["customer_group"].notna().any():
        g = o["customer_group"]
    elif B.has("customers", "group") and B.customers["group"].notna().any():
        c = B.customers
        if "customer_id" in c.columns and c["customer_id"].notna().any() and B.has_customer_codes:
            m = c.assign(customer_id=c.customer_id.astype(str)).drop_duplicates("customer_id").set_index("customer_id")["group"]
            g = o["ckey"].map(m)
        elif "customer_name" in c.columns:
            m = c.assign(_k="C:" + c.customer_name.map(lambda n: norm_key(split_phone(n)[0])))
            m = m.drop_duplicates("_k").set_index("_k")["group"]
            g = o["ckey"].map(m)
    if g is None:
        raise Unanswerable("không có nhóm khách")
    return g.where(o["ckey"].notna()).map(lambda v: norm_key(v) if isinstance(v, str) else None)


def staff_keys(B, staff):
    """Normalized identifiers (name, id, aliases) that denote the same staff member as `staff`."""
    s = norm_key(staff)
    keys = {s}
    if "staff" in B.t:
        st = B.t["staff"]
        for _, r in st.iterrows():
            ids = [r.get("staff_id"), r.get("staff_name")]
            al = r.get("aliases")
            if isinstance(al, (list, tuple)):
                ids += list(al)
            elif isinstance(al, str):
                ids += re.split(r"[,;|]", al)
            ids = {norm_key(x) for x in ids if isinstance(x, str) and x.strip()}
            if s in ids:
                keys |= ids
    return keys


def _match_staff(B, o, staff):
    keys = staff_keys(B, staff)
    m = pd.Series(False, index=o.index)
    for c in ("staff", "staff_id"):
        if c in o.columns:
            m |= o[c].map(norm_key).isin(keys)
    return m


def order_count(B, p=None, customer=None, staff=None, payment=None, channel=None, shift=None, order_filter=None,
                customer_group=None, products=None, group=None, line_filter=None):
    """Number of valid orders (§1) with the same filters as revenue(); product/group/line filters count the orders
    containing at least one matching line."""
    o = filter_orders(B, p, customer, staff, payment, channel, shift, order_filter, customer_group)
    if products is not None or group is not None or line_filter is not None:
        li = _filter_lines(B, p, o, products, group, line_filter)
        o = o[o.order_id.isin(set(li.order_id))]
    return int(o.order_id.nunique())


def avg_order_value(B, p=None, **kw):
    """revenue(filters) / order_count(filters), rounded to đồng."""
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


def rank(series, k=None, ascending=False, tie=None):
    """Sort a Series (index = codes/keys) by value desc (default); ties broken by tie(key) ascending (default: the
    key itself, numerically when all keys are numbers). Return the top-k index."""
    idx = list(series.index)
    if tie is not None:
        tk = [tie(x) for x in idx]
    elif all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in idx):
        tk = [float(x) for x in idx]
    else:
        tk = [str(x) for x in idx]
    df = pd.DataFrame({"t": tk, "v": series.values, "orig": idx})
    df = df.sort_values(["v", "t"], ascending=[ascending, True], kind="mergesort")
    out = list(df["orig"])
    return out[:k] if k else out


def product_tie(B):
    """Tie key for products: the product code, else the display name (rulebook §9)."""
    return lambda k: str(k) if not str(k).startswith("N:") else B.product_name(k)


def customer_tie(B):
    """Tie key for customers: the customer code, else the display name."""
    return lambda k: str(k) if not str(k).startswith("C:") else str(B.customer_name(k))


def product_qty(B, p=None, by="qty_base", group=None):
    """Series pkey -> metric over valid orders, items only. by: 'qty_base' (bán chạy), 'amount' (doanh thu),
    'orders' (number of distinct orders containing the item, ưa chuộng), 'profit' (lãi gộp)."""
    li = B.lines_in(p, items_only=True)
    if group is not None:
        li = li[li.pkey.isin(B.products_in_group(group))]
    if by == "orders":
        return li.groupby("pkey")["order_id"].nunique()
    if by == "profit":
        if "cost_unit" not in li.columns or li["cost_unit"].isna().all():
            raise Unanswerable("không có giá vốn trên dòng bán")
        li = li.assign(_gp=li["amount"] - li["qty"] * li["cost_unit"].fillna(0))
        return li.groupby("pkey")["_gp"].sum()
    return li.groupby("pkey")[by].sum()


def top_products(B, p=None, k=None, by="qty_base", ascending=False, group=None, names=True):
    s = product_qty(B, p, by=by, group=group)
    keys = rank(s, k, ascending=ascending, tie=product_tie(B))
    return [B.product_name(x) for x in keys] if names else keys


def popular_product(B, p=None, group=None):
    """Mặt hàng được ưa chuộng nhất: item present in the most valid orders."""
    return top_products(B, p, 1, by="orders", group=group)[0]


def customer_metric(B, p=None, by="revenue"):
    """Series ckey -> metric (walk-ins excluded). by: revenue | orders | days (buying days) | aov | cancelled
    (number of cancelled orders, all statuses considered)."""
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
    if by == "cancelled":
        s = s[s > 0]
    if s.empty:
        raise Unanswerable("không có khách phù hợp trong kỳ")
    keys = rank(s, k, tie=customer_tie(B))
    return [B.customer_name(x) for x in keys] if names else keys


def loyal_customer(B, p=None):
    """Khách trung thành nhất: most distinct buying days (valid orders)."""
    return top_customers(B, p, 1, by="days")[0]


def big_spender(B, p=None, min_orders=3):
    """Khách sộp nhất: highest average order value among customers with >= 3 valid orders."""
    return top_customers(B, p, 1, by="aov", min_orders=min_orders)[0]


def fickle_customer(B, p=None):
    """Khách hay đổi ý nhất: most cancelled orders."""
    return top_customers(B, p, 1, by="cancelled")[0]


def customers_bought(B, p):
    o = B.orders_in(p)
    return set(o.ckey.dropna())


def _staff_col(o):
    for c in ("staff", "staff_id"):
        if c in o.columns and o[c].notna().any():
            return c
    raise Unanswerable("không có cột nhân viên")


def staff_metric(B, p=None, by="revenue", valid=True):
    """Series staff (orders.staff, else staff_id) -> revenue | orders (tickets, incl. warranty) | days (working days =
    days with >= 1 order/ticket) | commission (revenue x staff.commission_pct / 100)."""
    o = B.orders_in(p, valid=valid)
    col = _staff_col(B.orders)
    o = o[o[col].notna()]
    if by == "orders":
        return o.groupby(col).order_id.nunique()
    if by == "days":
        return o.groupby(col).order_date.nunique()
    r = B.order_revenue(p).reindex(o.order_id).fillna(0).values
    s = pd.Series(r, index=o[col].values).groupby(level=0).sum()
    if by == "commission":
        pctc = staff_attr(B, "commission_pct")
        return pd.Series({k: money(v * _lookup_staff(B, pctc, k) / 100) for k, v in s.items()})
    return s


def _lookup_staff(B, attr_series, staff):
    keys = staff_keys(B, staff)
    for k, v in attr_series.items():
        if norm_key(k) in keys:
            return v
    raise Unanswerable(f"không có thông tin của nhân viên '{staff}'")


def staff_attr(B, col):
    """Series staff_name -> staff-table column (e.g. commission_pct, start_date)."""
    if not B.has("staff", col):
        raise Unanswerable(f"danh sách nhân viên không có cột {col}")
    st = B.t["staff"]
    name = "staff_name" if "staff_name" in st.columns else "staff_id"
    return st.set_index(name)[col]


def commission_table(B, p, columns=("tho", "hoa_hong")):
    """Hoa hồng: commission_pct x the staff member's revenue in p, every staff member with a %, desc."""
    pctc = staff_attr(B, "commission_pct").dropna()
    rev = staff_metric(B, p, by="revenue")
    rows = []
    for name, pc in pctc.items():
        v = sum(val for k, val in rev.items() if norm_key(k) in staff_keys(B, name))
        rows.append([name, money(v * pc / 100)])
    rows.sort(key=lambda r: (-r[1], str(r[0])))
    return {"columns": list(columns), "rows": rows}


def commission(B, p, staff):
    """Commission of one staff member in p."""
    for name, v in commission_table(B, p)["rows"]:
        if norm_key(name) in staff_keys(B, staff):
            return v
    raise Unanswerable(f"không có hoa hồng của '{staff}'")


def top_staff(B, p=None, by="revenue", k=1, names=True):
    """Best staff: by='revenue' (bán giỏi nhất), 'orders' (nhiều phiếu/lượt nhất), 'days' (chăm chỉ nhất).
    Returns a name (k=1) or list. Ties by staff id/name."""
    s = staff_metric(B, p, by=by)
    keys = rank(s, k)
    keys = [staff_display(B, x) for x in keys] if names else keys
    return keys[0] if k == 1 else keys


def staff_display(B, staff):
    """Canonical staff name (staff table) for a value written on orders; the value itself if unknown."""
    if "staff" in B.t and "staff_name" in B.t["staff"].columns:
        keys = staff_keys(B, staff)
        for _, r in B.t["staff"].iterrows():
            if norm_key(r.get("staff_name")) in keys or norm_key(r.get("staff_id")) in keys:
                return r.get("staff_name") if isinstance(r.get("staff_name"), str) else staff
    return staff


# ---------------------------------------------------------------- days, hours, months
def daily_orders(B, p):
    """Series date -> number of valid orders, days with orders only."""
    o = B.orders_in(p)
    return o.groupby("order_date").order_id.nunique().sort_index()


def busiest_day(B, p, by="orders"):
    """'YYYY-MM-DD' of the day with the most valid orders (ngày đắt khách) or by='revenue' (bán nhiều tiền nhất).
    Ties: earliest day."""
    s = daily_orders(B, p) if by == "orders" else daily_revenue(B, p)
    if s.empty:
        raise Unanswerable("không có đơn trong kỳ")
    return pd.Timestamp(rank(s, 1, tie=lambda d: pd.Timestamp(d).value)[0]).strftime("%Y-%m-%d")


def peak_hour(B, p):
    """Giờ cao điểm: start hour (int) of the 1-hour slot with most valid orders by order_time. Ties: earlier hour."""
    if not has_time_of_day(B.orders):
        raise Unanswerable("không có giờ tạo đơn")
    o = B.orders_in(p)
    h = pd.to_datetime(o["order_time"]).dropna().dt.hour
    if h.empty:
        raise Unanswerable("không có đơn trong kỳ")
    s = h.value_counts()
    return int(rank(s, 1, tie=float)[0])


def best_month(B, periods, by="revenue", lowest=False):
    """Among month Periods, the one with the highest (lowest=True: lowest) revenue / order count -> 'YYYY-MM'."""
    f = (lambda q: revenue(B, q)) if by == "revenue" else (lambda q: order_count(B, q))
    vals = pd.Series({q.start.strftime("%Y-%m"): f(q) for q in periods})
    return rank(vals, 1, ascending=lowest)[0]


def weekday_avg(B, p, wd, by="orders"):
    """Trung bình mỗi ngày thứ X: total over days with weekday wd (0=Mon..6=Sun) in p / number of such days in p
    (days without orders included). by: 'orders' | 'revenue' | 'qty_base'. Rounded to 2 decimals (revenue: đồng)."""
    p = B.check_period(p)
    n = weekday_count(p, wd)
    if n == 0:
        raise Unanswerable("kỳ không có ngày thứ này")
    if by == "orders":
        s = daily_orders(B, p)
    elif by == "revenue":
        s = daily_revenue(B, p)
    else:
        li = B.lines_in(p, items_only=True)
        s = li.groupby("order_date")["qty_base"].sum()
    s = s[pd.to_datetime(s.index).weekday == wd]
    v = float(s.sum()) / n
    return money(v) if by == "revenue" else round_half_up(v, 2)


def count_orders_at_least(B, p, threshold, **kw):
    """Number of valid orders whose revenue >= threshold ('từ X trở lên'; use > via threshold+1 for 'trên X')."""
    o = filter_orders(B, p, **kw)
    r = B.order_revenue(p).reindex(o.order_id).fillna(0)
    return int((r >= threshold).sum())


def count_days_at_least(B, p, threshold):
    """Number of days in p whose revenue >= threshold."""
    return int((daily_revenue(B, p) >= threshold).sum())
