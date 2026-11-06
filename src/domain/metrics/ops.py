"""Operations: deliveries in several trips, shift cash report, payment by time of day."""
import pandas as pd

from ..errors import Unanswerable
from ..numbers import money
from ..parsing import norm_key


def _deliveries(B):
    if "deliveries" not in B.t:
        raise Unanswerable("không có sổ giao hàng")
    dv = B.deliveries.copy()
    dv["order_id"] = dv["order_id"].astype(str)
    dv["d"] = pd.to_datetime(dv["delivery_date"]).dt.normalize()
    dv = dv[dv.d <= B.asof]  # counted up to today
    dv["od"] = dv["order_id"].map(B.orders.set_index("order_id").order_date)
    if "trip_no" not in dv.columns:
        dv["trip_no"] = dv["d"]
    return dv


def delivery_trips(B, p):
    """Số đợt giao trong kỳ: distinct (order, trip) with a delivery date in p (up to today), any order status."""
    p = B.check_period(p)
    dv = _deliveries(B)
    dv = dv[(dv.d >= p.start) & (dv.d <= p.end)]
    return int(len(dv[["order_id", "trip_no"]].drop_duplicates()))


def multi_trip_orders(B, p, min_trips=2):
    """Orders placed in p already delivered (up to today) in >= min_trips distinct trips."""
    p = B.check_period(p)
    dv = _deliveries(B)
    dv = dv[(dv.od >= p.start) & (dv.od <= p.end)]
    n = dv.groupby("order_id").trip_no.nunique()
    return int((n >= min_trips).sum())


def delivered_qty(B, pkey, p=None, by_delivery_date=False):
    """Base quantity of item pkey delivered up to today, for orders placed in p (by_delivery_date=True: trips dated
    in p)."""
    dv = _deliveries(B)
    if p is not None:
        p = B.check_period(p)
        col = "d" if by_delivery_date else "od"
        dv = dv[(dv[col] >= p.start) & (dv[col] <= p.end)]
    dv = dv[B._pkey(dv) == pkey]
    col = "qty_base" if "qty_base" in dv.columns and dv["qty_base"].notna().any() else "qty"
    return float(dv[col].sum())


def _cash_payments(B):
    if "payments" not in B.t:
        raise Unanswerable("không có dữ liệu thanh toán")
    pay = B.payments.copy()
    meth = pay["method"].map(norm_key) if "method" in pay.columns else None
    if meth is None or meth.eq("").all():
        raise Unanswerable("phiếu thu không ghi hình thức thanh toán")
    pay = pay[meth.str.contains("tien mat|cash", regex=True)]
    pay["t"] = pd.to_datetime(pay["pay_time"])
    return pay


def cash_collected(B, p, shift=None):
    """Báo cáo tiền mặt (theo ca): cash payments by PAYMENT time in p, including debt repayments.
    shift: 'sáng' 06:00–13:59 | 'chiều' 14:00–21:59 | None (whole day)."""
    p = B.check_period(p)
    pay = _cash_payments(B)
    d = pay.t.dt.normalize()
    pay = pay[(d >= p.start) & (d <= p.end)]
    if shift is not None:
        t = pay.t
        if not ((t.dt.hour != 0) | (t.dt.minute != 0)).any():
            raise Unanswerable("phiếu thu không ghi giờ")
        h = t.dt.hour
        s = norm_key(shift)
        pay = pay[(h >= 6) & (h < 14)] if "sang" in s else pay[(h >= 14) & (h < 22)]
    return money(pay["amount"].sum())


def cash_shift_report(B, p, shift=None, col=None):
    """Sum of the shop's own shift cash report (cash_shifts table) over days in p, optionally one shift."""
    if "cash_shifts" not in B.t:
        raise Unanswerable("không có báo cáo ca")
    cs = B.cash_shifts
    p = B.check_period(p)
    d = pd.to_datetime(cs["date"]).dt.normalize()
    m = (d >= p.start) & (d <= p.end)
    if shift is not None and "shift" in cs.columns:
        m &= cs["shift"].map(norm_key).str.contains(norm_key(shift).replace("ca ", ""))
    col = col or next((c for c in ("cash_amount", "cash_net", "cash_collected", "amount") if c in cs.columns), None)
    if col is None:
        raise Unanswerable("báo cáo ca không có cột tiền mặt")
    return money(cs.loc[m, col].sum())
