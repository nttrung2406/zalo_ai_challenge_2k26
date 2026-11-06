"""Customer debt metrics (§4) and installments (phone shops).

Paid-amount semantics:
  * `payments` rows are dated payments (pay_time). Money dated on/before the order date is "paid at purchase";
    later money is a repayment (trả nợ / thu nợ).
  * `orders.paid_at_purchase` is the amount paid ON the order date only. It is used only for orders that have no
    payment row dated on/before their order date (otherwise it would double count). A column that turns out to be
    cumulative (equal to the sum of the order's payment rows, later ones included) is ignored.
  * An order with no paid information at all (no row, NaN paid_at_purchase) counts as fully paid at purchase when its
    payment method is a non-credit one, and as unpaid when it is 'ghi nợ' / 'trả góp'.
  * No paid-amount source at all (no payments table, no paid_at_purchase) -> Unanswerable.
"""
import pandas as pd

from ..errors import Unanswerable
from ..numbers import money
from ..parsing import norm_key
from ..periods import _d

CREDIT = ("ghi nợ", "trả góp")


def _debt_orders(B):
    o = B.orders
    o = o[(o.status != "huỷ") & (o.order_date <= B.asof)]
    if "payment_method" in o.columns:
        o = o[~o.payment_method.isin(["cod", "sàn tmđt"])]
    if "channel" in o.columns:
        o = o[~o.channel.astype(str).map(norm_key).str.contains("san|tmdt|shopee|lazada|tiki|tiktok", regex=True)]
    return o


def _payable(o):
    if "total_payable" in o.columns and o["total_payable"].notna().any():
        return o.set_index("order_id")["total_payable"]
    raise Unanswerable("không có số tiền khách phải trả")


def _has_paid_source(B):
    return ("payments" in B.t and len(B.payments)) or B.has("orders", "paid_at_purchase")


def _pay_rows(B):
    """payments with str order_id, day `d` and the order date `od` (rows of unknown orders dropped)."""
    if "payments" not in B.t:
        return pd.DataFrame(columns=["order_id", "d", "amount", "od"])
    pay = B.payments
    pay = pd.DataFrame({"order_id": pay["order_id"].astype(str), "d": pd.to_datetime(pay["pay_time"]).dt.normalize(),
                        "amount": pd.to_numeric(pay["amount"], errors="coerce").fillna(0.0)})
    od = B.orders.set_index("order_id")["order_date"]
    pay["od"] = pay["order_id"].map(od)
    return pay[pay["od"].notna()]


def _paid_at_column_usable(B, pay):
    """False when orders.paid_at_purchase is really a cumulative 'đã trả' amount duplicating the payment rows."""
    if not B.has("orders", "paid_at_purchase"):
        return False
    pa = B.orders.set_index("order_id")["paid_at_purchase"]
    if pay.empty:
        return True
    later = pay[pay.d > pay.od]
    ids = later.order_id.unique()
    if len(ids) == 0:
        return True
    tot = pay.groupby("order_id").amount.sum().reindex(ids)
    v = pa.reindex(ids)
    m = v.notna() & (v > 0)
    if m.sum() < 3:
        return True
    same = ((v[m] - tot[m]).abs() < 1).mean()
    return same < 0.8


def purchase_paid(B, orders=None):
    """Series order_id -> amount paid at purchase (on or before the order date)."""
    if not _has_paid_source(B):
        raise Unanswerable("dữ liệu không ghi số tiền khách đã trả")
    o = orders if orders is not None else _debt_orders(B)
    ids = o.order_id.values
    pay = _pay_rows(B)
    early = pay[pay.d <= pay.od].groupby("order_id").amount.sum()
    any_row = set(pay.order_id)
    paid = early.reindex(ids)
    has_early = paid.notna()
    oi = o.set_index("order_id")
    fallback = pd.Series(float("nan"), index=ids)
    if _paid_at_column_usable(B, pay):
        fallback = oi["paid_at_purchase"].reindex(ids).astype(float)
    # no info at all: non-credit order -> fully paid at purchase; credit order -> 0
    if "payment_method" in oi.columns:
        credit = oi["payment_method"].reindex(ids).isin(CREDIT).values
    else:
        credit = pd.Series(True, index=ids).values
    full = _payable(o).reindex(ids) if "total_payable" in o.columns else pd.Series(0.0, index=ids)
    noinfo = fallback.isna() & ~pd.Series(ids, index=ids).isin(any_row)
    default = pd.Series(0.0, index=ids).where(credit, full.fillna(0.0))
    fb = fallback.where(fallback.notna(), default.where(noinfo, 0.0))
    return paid.where(has_early, fb).fillna(0.0)


def paid_until(B, x, orders=None):
    """Series order_id -> amount paid up to end of day x (paid at purchase + later payment rows dated <= x)."""
    x = _d(x)
    o = orders if orders is not None else _debt_orders(B)
    paid = purchase_paid(B, o).where(o.set_index("order_id").order_date.reindex(o.order_id.values).values <= x, 0.0)
    pay = _pay_rows(B)
    later = pay[(pay.d > pay.od) & (pay.d <= x)].groupby("order_id").amount.sum()
    return paid.add(later.reindex(paid.index).fillna(0.0), fill_value=0.0)


def debt_by_order(B, x=None):
    """Series order_id -> remaining debt (>0 only) at end of day x (default today)."""
    x = _d(x if x is not None else B.asof)
    o = _debt_orders(B)
    o = o[o.order_date <= x]
    rem = _payable(o).reindex(o.order_id) - paid_until(B, x, o).reindex(o.order_id).fillna(0)
    rem = rem.round(6)
    return rem[rem > 0.5]


def total_debt(B, x=None):
    return money(debt_by_order(B, x).sum())


def debt_by_customer(B, x=None):
    """Series ckey -> remaining debt (walk-in orders excluded)."""
    d = debt_by_order(B, x)
    ck = B.orders.set_index("order_id").ckey.reindex(d.index)
    d = d[ck.notna()]
    return d.groupby(ck[ck.notna()]).sum()


def debtor_count(B, x=None):
    """Số khách còn nợ at end of x."""
    return int(len(debt_by_customer(B, x)))


def debt_table(B, x=None, k=None, columns=("khach_hang", "so_tien_no")):
    """Top-k debtors table {"columns", "rows"}: debt desc, ties by customer key (code)."""
    from .sales import rank
    s = debt_by_customer(B, x)
    keys = rank(s, k)
    return {"columns": list(columns), "rows": [[B.customer_name(c), money(s[c])] for c in keys]}


def debt_age(B, x=None):
    """Series order_id -> age in days from order date to x, for orders still in debt."""
    x = _d(x if x is not None else B.asof)
    d = debt_by_order(B, x)
    od = B.orders.set_index("order_id").order_date.reindex(d.index)
    return (x - od).dt.days


def debt_age_buckets(B, x=None, edges=(7, 15)):
    """Remaining debt split by age: [0..e1], [e1+1..e2], ..., [> last]. Default -> [0–7, 8–15, >15] days."""
    d = debt_by_order(B, x)
    a = debt_age(B, x).reindex(d.index)
    out, lo = [], -1
    for e in edges:
        out.append(money(d[(a > lo) & (a <= e)].sum()))
        lo = e
    out.append(money(d[a > lo].sum()))
    return out


def debt_older_than(B, x=None, days=7):
    """Debt of orders whose age is strictly more than `days` days (quá/hơn N ngày)."""
    d = debt_by_order(B, x)
    a = debt_age(B, x).reindex(d.index)
    return money(d[a > days].sum())


def _credit_orders(B):
    o = B.orders
    o = o[(o.status != "huỷ") & (o.order_date <= B.asof)]
    if "payment_method" not in o.columns:
        raise Unanswerable("không có hình thức thanh toán")
    return o[o.payment_method.isin(CREDIT)]


def new_debt(B, p, customer=None):
    """Nợ thêm: unpaid part at the end of the purchase day of credit orders placed in p."""
    p = B.check_period(p)
    o = _credit_orders(B)
    o = o[(o.order_date >= p.start) & (o.order_date <= p.end)]
    if customer is not None:
        o = o[o.ckey == customer]
    if o.empty:
        return 0
    rem = _payable(o).reindex(o.order_id) - purchase_paid(B, o).reindex(o.order_id).fillna(0)
    return money(rem.clip(lower=0).sum())


def repayments(B, p, customer=None):
    """Trả nợ / thu nợ: payments dated in p, after the purchase day, of credit orders (any order date/status)."""
    p = B.check_period(p)
    o = _credit_orders(B)
    if customer is not None:
        o = o[o.ckey == customer]
    if "payments" not in B.t:
        raise Unanswerable("không có dữ liệu thanh toán")
    pay = _pay_rows(B)
    pay = pay[pay.order_id.isin(set(o.order_id))]
    pay = pay[(pay.d > pay.od) & (pay.d >= p.start) & (pay.d <= p.end) & (pay.d <= B.asof)]
    return money(pay.amount.sum())


# ---------------------------------------------------------------- payment terms (debt_terms)
def due_orders(B, p=None, after=None):
    """Credit orders (placed up to today) by due date in debt_terms: due in period p, or due strictly after day
    `after` (e.g. after=B.asof: 'hạn sau hôm nay'). Returns the number of orders."""
    if "debt_terms" not in B.t:
        raise Unanswerable("không có sổ hạn thanh toán")
    dt_ = B.debt_terms.copy()
    dt_["order_id"] = dt_["order_id"].astype(str)
    od = B.orders.set_index("order_id").order_date
    dt_ = dt_[dt_.order_id.map(od) <= B.asof]
    due = pd.to_datetime(dt_["due_date"]).dt.normalize()
    m = pd.Series(True, index=dt_.index)
    if p is not None:
        m &= (due >= p.start) & (due <= p.end)
    if after is not None:
        m &= due > _d(after)
    return int(dt_.loc[m, "order_id"].nunique())


# ---------------------------------------------------------------- installments (trả góp)
def installments_state(B, x=None):
    """One row per installment with paid-by-x allocation. Columns: order_id, ckey, customer_name, due_date,
    amount_due, paid (allocated to the earliest installments of the order), remaining, overdue (due strictly before
    x and not fully paid), due_le (due on/before x). Only contracts whose order date <= x."""
    if "installments" not in B.t:
        raise Unanswerable("không có sổ trả góp")
    x = _d(x if x is not None else B.asof)
    ins = B.installments.copy()
    ins["order_id"] = ins["order_id"].astype(str)
    od = B.orders.set_index("order_id").order_date
    ins["od"] = ins["order_id"].map(od)
    if "due_date" not in ins.columns or "amount_due" not in ins.columns:
        raise Unanswerable("sổ trả góp thiếu hạn / số tiền mỗi kỳ")
    ins["due_date"] = pd.to_datetime(ins["due_date"]).dt.normalize()
    ins = ins[ins["od"].isna() | (ins["od"] <= x)]
    ins = ins.sort_values(["order_id", "due_date"], kind="mergesort")
    # paid by x per order: installments paid columns, else payment rows after the order date
    if "paid_amount" in ins.columns:
        pdate = pd.to_datetime(ins["paid_date"]).dt.normalize() if "paid_date" in ins.columns else pd.Series(pd.NaT, index=ins.index)
        ok = pdate.isna() | (pdate <= x)
        paid_tot = ins["paid_amount"].where(ok, 0).fillna(0).groupby(ins["order_id"]).sum()
    else:
        pay = _pay_rows(B)
        pay = pay[(pay.d > pay.od) & (pay.d <= x)]
        paid_tot = pay.groupby("order_id").amount.sum()
    rows = []
    for oid, g in ins.groupby("order_id", sort=False):
        left = float(paid_tot.get(oid, 0.0))
        for _, r in g.iterrows():
            amt = float(r["amount_due"] or 0)
            a = min(amt, max(left, 0.0))
            left -= a
            rows.append((oid, r["due_date"], amt, a))
    st = pd.DataFrame(rows, columns=["order_id", "due_date", "amount_due", "paid"])
    st["remaining"] = st["amount_due"] - st["paid"]
    st["due_le"] = st["due_date"] <= x
    st["overdue"] = (st["due_date"] < x) & (st["remaining"] > 0.5)
    o = B.orders.set_index("order_id")
    st["ckey"] = st["order_id"].map(o["ckey"]) if "ckey" in o.columns else None
    first = ins.drop_duplicates("order_id").set_index("order_id")
    if st["ckey"].isna().any():
        for c in ("customer_id", "customer_name"):
            if c in first.columns:
                alt = st["order_id"].map(first[c])
                st["ckey"] = st["ckey"].where(st["ckey"].notna(),
                                              alt.map(lambda v: None if pd.isna(v) else (str(v) if c == "customer_id" else "C:" + norm_key(v))))
    name = st["order_id"].map(first["customer_name"]) if "customer_name" in first.columns else None
    st["customer_name"] = name if name is not None else st["ckey"]
    return st


def installment_remaining(B, x=None, customer=None):
    """Tiền góp còn lại chưa trả (incl. installments not yet due)."""
    st = installments_state(B, x)
    if customer is not None:
        st = st[st.ckey == customer]
    return money(st.remaining.clip(lower=0).sum())


def installment_overdue(B, x=None, customer=None):
    """Tiền góp quá hạn: unpaid part of installments due strictly before x."""
    st = installments_state(B, x)
    if customer is not None:
        st = st[st.ckey == customer]
    return money(st.loc[st.overdue, "remaining"].sum())


def overdue_customers(B, x=None):
    """Number of customers with at least one overdue (due < x, not fully paid) installment."""
    st = installments_state(B, x)
    return int(st.loc[st.overdue, "ckey"].nunique())


def installments_due_count(B, customer, x=None, strict=False):
    """Số kỳ góp đã tới hạn of a customer (due <= x; strict=True: due < x)."""
    x = _d(x if x is not None else B.asof)
    st = installments_state(B, x)
    st = st[st.ckey == customer]
    return int((st.due_date < x).sum() if strict else (st.due_date <= x).sum())
