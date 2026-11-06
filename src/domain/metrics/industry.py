"""Industry rules (rulebook §6): coffee sizes, pharmacy, mother & baby, motorbike repair, phone shop.

Every helper reads canonical columns only and raises Unanswerable when the shop does not record them.
"""
import re

import pandas as pd

from ..errors import Unanswerable
from ..numbers import money, pct
from ..parsing import norm_key, parse_imeis
from ..synonyms import canon_name


def _need(B, table, *cols):
    if not B.has(table, *cols):
        raise Unanswerable(f"dữ liệu không ghi {table}.{'/'.join(cols)}")


# ---------------------------------------------------------------- coffee
def name_size(name):
    """'Cà phê sữa (M)' -> 'M' (size = '(X)' at the end of the name, case-insensitive), else None."""
    m = re.search(r"\(\s*([A-Za-z]{1,3})\s*\)\s*$", str(name or ""))
    return m.group(1).upper() if m else None


def size_qty(B, p, size, by="qty_base"):
    """Size M / L: qty_base (or by='amount') of valid item lines whose product name ends with '(size)'."""
    li = B.lines_in(p, items_only=True)
    names = li.pkey.map(lambda k: B.product_name(k))
    m = names.map(name_size).eq(size.upper()) | li.product_name.map(name_size).eq(size.upper())
    return float(li.loc[m, by].sum())


# ---------------------------------------------------------------- pharmacy
def rx_products(B, rx=True):
    """pkeys of prescription drugs (products.is_rx True); rx=False -> every other catalog item (không kê đơn)."""
    _need(B, "products", "is_rx")
    pr = B.products
    flag = pr["is_rx"].fillna(False).astype(bool)
    keys = B._pkey(pr)
    return set(keys[flag == rx])


def ingredient_products(B, ingredient):
    """pkeys whose catalog active_ingredient equals `ingredient` exactly (combinations are their own kind)."""
    _need(B, "products", "active_ingredient")
    pr = B.products
    m = pr["active_ingredient"].map(norm_key) == norm_key(ingredient)
    if not m.any():
        raise Unanswerable(f"không có hoạt chất '{ingredient}'")
    return set(B._pkey(pr)[m])


# ---------------------------------------------------------------- catalog attributes (mẹ & bé: size, số, brand)
def _attr_of(B, attr):
    _need(B, "products", attr)
    pr = B.products
    return pd.Series(pr[attr].values, index=B._pkey(pr).values)


def catalog_qty(B, p, by, group=None, **where):
    """Series <catalog column value> -> qty_base sold (valid orders, items only). Items with an empty `by` cell are
    left out. group: catalog group name; where: other catalog columns that must equal a value (normalized),
    e.g. catalog_qty(B, p, 'brand', group='Sữa bột', size_label='2')."""
    li = B.lines_in(p, items_only=True)
    if group is not None:
        li = li[li.pkey.isin(B.products_in_group(group))]
    for col, val in where.items():
        a = _attr_of(B, col)
        ok = set(a.index[a.map(norm_key) == norm_key(val)])
        li = li[li.pkey.isin(ok)]
    a = _attr_of(B, by)
    v = li.pkey.map(a)
    ok = v.notna() & (v.astype(str).str.strip() != "")
    return li[ok].groupby(v[ok])["qty_base"].sum()


def attr_qty(B, p, attr, value, group=None):
    """qty_base sold of items whose catalog `attr` (size_label, brand, ...) equals value (normalized)."""
    s = catalog_qty(B, p, attr, group=group)
    return float(s[s.index.map(norm_key) == norm_key(value)].sum())


def attr_share(B, p, attr, value, group):
    """Share (%) of items with catalog attr == value in the total qty_base of EVERY item of `group` (e.g. 'Bỉm tã'),
    including items whose attr cell is empty."""
    li = B.lines_in(p, items_only=True)
    li = li[li.pkey.isin(B.products_in_group(group))]
    return pct(attr_qty(B, p, attr, value, group=group), float(li.qty_base.sum()))


def order_extra(B, p, col):
    """Sum of an order money column as a POSITIVE number over valid orders by invoice date:
    col = 'voucher' | 'points_discount' | 'shipping_fee' | 'order_discount' | 'trade_in' | 'total_payable'."""
    _need(B, "orders", col)
    o = B.orders_in(p)
    return money(o[col].abs().sum())


def new_members(B, p):
    """Khách thành viên mới: customers with register_date in p (bought or not)."""
    _need(B, "customers", "register_date")
    if p.start > B.asof:
        raise Unanswerable("kỳ sau hôm nay")
    d = pd.to_datetime(B.customers["register_date"]).dt.normalize()
    return int(((d >= p.start) & (d <= min(p.end, B.asof))).sum())


# ---------------------------------------------------------------- motorbike repair
_OIL_BRANDS = r"motul|castrol|shell|total|repsol|liqui|mobil|caltex|petrolimex|plc|yamalube|eneos|idemitsu|fuchs|valvoline|aispec"


def job_labels(text):
    """Normalized job labels of a repair job text (one or several jobs). Rules (§6 Sửa xe):
    'nhớt' alone = engine oil (thay_nhot), not gear oil (nhot_lap: láp / hộp số / dầu láp);
    plain 'ruột' = replace the tube (thay_ruot), 'vá' = patch (va); sửa điện excludes bulbs (bong_den) and battery
    (ac_quy)."""
    k = canon_name(text)
    labels = set()
    for part in re.split(r"\s*(?:\+|,|;|/| và | va )\s*", k) if k else []:
        t = f" {part} "
        if re.search(r" (lap|hop so|nhot cau|nhot hop so|nhot lap) ", t) or "nhot lap" in t:
            labels.add("nhot_lap")
        elif re.search(r" nhot ", t) or re.search(rf" ({_OIL_BRANDS}) ", t) or re.search(r" nhot hang ", t):
            labels.add("thay_nhot")
        if re.search(r" va ", t):
            labels.add("va")
        elif re.search(r" ruot ", t):
            labels.add("thay_ruot")
        if re.search(r" (bong den|bong|den pha|den xi nhan|den) ", t):
            labels.add("bong_den")
        if re.search(r" (ac quy|binh dien|binh) ", t):
            labels.add("ac_quy")
        if re.search(r" dien ", t) and not re.search(r" (bong den|ac quy|binh dien) ", t):
            labels.add("sua_dien")
        if re.search(r" (bao duong|bdtq|bao tri) ", t):
            labels.add("bao_duong")
        if re.search(r" rua ", t):
            labels.add("rua_xe")
        if re.search(r" noi ", t):
            labels.add("noi")
        if re.search(r"\b(ma thang|bo thang|thang|ma truoc|ma sau|bo truoc|bo sau)\b", t):
            labels.add("thang")
        if re.search(r" (bu gi) ", t):
            labels.add("bugi")
        if re.search(r" (sen|nhong|dia) ", t):
            labels.add("sen")
        if re.search(r" (lop|vo) ", t):
            labels.add("lop")
        if re.search(r" (kim phun|chech hoa khi|che hoa khi|bo chech) ", t):
            labels.add("kim_phun")
        if re.search(r" (loc gio) ", t):
            labels.add("loc_gio")
        if re.search(r" (son|dan keo|do xe) ", t):
            labels.add("son")
    return labels


def _job_query(job):
    lab = job_labels(job)
    if norm_key(job) in ("dien", "sua dien", "lam dien"):
        lab = {"sua_dien"}
    return lab


def _tickets(B, p, valid=True):
    o = B.orders_in(p, valid=valid)
    w = o["is_warranty"].fillna(False).astype(bool) if "is_warranty" in o.columns else pd.Series(False, index=o.index)
    return o.assign(_w=w.values)


def ticket_count(B, p, staff=None, paid_only=False):
    """Số phiếu / lượt xe (warranty tickets included unless paid_only)."""
    o = _tickets(B, p)
    if staff is not None:
        from .sales import _match_staff
        o = o[_match_staff(B, o, staff)]
    if paid_only:
        o = o[~o._w]
    return int(o.order_id.nunique())


def warranty_tickets(B, p):
    """Number of warranty tickets dated in p (repair shop: orders.is_warranty)."""
    _need(B, "orders", "is_warranty")
    o = _tickets(B, p)
    return int(o._w.sum())


def avg_ticket_value(B, p):
    """Tiền trung bình một phiếu: revenue / number of PAID tickets (warranty tickets excluded)."""
    o = _tickets(B, p)
    n = int((~o._w).sum())
    if n == 0:
        raise Unanswerable("không có phiếu có thu tiền")
    r = B.order_revenue(p).reindex(o.order_id).fillna(0)
    return money(float(r.sum()) / n)


def job_tickets(B, p, job):
    """Lượt xe có làm <job>: paid tickets (warranty excluded) with at least one job matching `job`
    (e.g. 'thay nhớt', 'nhớt láp', 'vá', 'thay ruột', 'sửa điện', 'bảo dưỡng')."""
    want = _job_query(job)
    if not want:
        raise Unanswerable(f"không nhận ra việc '{job}'")
    o = _tickets(B, p)
    o = o[~o._w]
    li = B.lines_in(p)
    li = li[li.order_id.isin(set(o.order_id))]
    col = "job" if "job" in li.columns and li["job"].notna().any() else "product_name"
    hit = li[col].map(lambda t: bool(job_labels(t) & want))
    if col == "job":  # also accept the text as written
        hit |= li["product_name"].map(lambda t: bool(job_labels(t) & want))
    return int(li.loc[hit, "order_id"].nunique())


def _model_key(m):
    return re.sub(r"\s+", "", canon_name(m))


def vehicle_count(B, p, model=None):
    """Số chiếc xe: distinct plates in p (warranty tickets included), optionally of one vehicle model (spelling /
    abbreviation-insensitive)."""
    _need(B, "orders", "plate")
    o = _tickets(B, p)
    if model is not None:
        _need(B, "orders", "vehicle_model")
        q = _model_key(model)
        o = o[o.vehicle_model.map(_model_key) == q]
    return int(o.plate.dropna().map(lambda s: re.sub(r"[\W_]+", "", str(s)).upper()).nunique())


def regular_vehicles(B, p, min_tickets=2):
    """Xe khách quen / xe tới nhiều lần: plates with >= min_tickets PAID tickets in p (warranty not a visit)."""
    _need(B, "orders", "plate")
    o = _tickets(B, p)
    o = o[~o._w & o.plate.notna()]
    n = o.groupby(o.plate.map(lambda s: re.sub(r"[\W_]+", "", str(s)).upper())).order_id.nunique()
    return int((n >= min_tickets).sum())


def model_revenue(B, p):
    """Series vehicle_model -> revenue of its tickets in p."""
    _need(B, "orders", "vehicle_model")
    o = _tickets(B, p)
    r = B.order_revenue(p).reindex(o.order_id).fillna(0).values
    return pd.Series(r, index=o.vehicle_model.values).groupby(level=0).sum()


# ---------------------------------------------------------------- phone shop
def phone_model(name):
    """Dòng máy: the name before the storage '…GB' ('iPhone 13 128GB Xanh' -> 'iPhone 13'); whole name otherwise."""
    s = str(name or "").strip()
    m = re.match(r"^(.*?)\s*\d+\s*(?:GB|TB)\b", s, flags=re.I)
    return (m.group(1) if m else s).strip()


def phone_brand(name):
    """Hãng: first word of the name; iPhone -> Apple."""
    w = str(name or "").strip().split()
    if not w:
        return None
    return "Apple" if w[0].lower().startswith("iphone") else w[0]


def _phone_groups(B, groups):
    if groups is not None:
        return {norm_key(g) for g in ([groups] if isinstance(groups, str) else groups)}
    _need(B, "products", "group")
    gs = {norm_key(g) for g in B.products["group"].dropna().unique()}
    out = {g for g in gs if re.search(r"\b(may|dien thoai|phone|smartphone)\b", g) and "phu kien" not in g}
    if not out:
        raise Unanswerable("không xác định được nhóm máy điện thoại")
    return out


def phone_lines(B, p, groups=None):
    """Valid sale lines of phones (catalog groups named like 'máy…' / 'điện thoại', or `groups`), with columns
    model (dòng máy) and brand (hãng). Trade-in phones are not sales lines."""
    gs = _phone_groups(B, groups)
    pr = B.products
    keys = set(B._pkey(pr)[pr["group"].map(norm_key).isin(gs)])
    li = B.lines_in(p, items_only=True)
    li = li[li.pkey.isin(keys)].copy()
    nm = li.pkey.map(lambda k: B.product_name(k))
    li["model"] = nm.map(phone_model)
    li["brand"] = nm.map(phone_brand)
    return li


def phones_sold(B, p, groups=None):
    return float(phone_lines(B, p, groups).qty.sum())


def payable_total(B, p):
    """Khách phải trả: sum of total_payable (after order discount and trade-in, incl. unpaid part) of valid orders."""
    return order_extra(B, p, "total_payable")


def trade_in_total(B, p):
    """Tiền thu máy cũ of valid orders in p."""
    return order_extra(B, p, "trade_in")


def warranty_rows(B, p=None):
    """Warranty visits (warranty table) dated in p (up to today)."""
    _need(B, "warranty", "date")
    w = B.warranty.copy()
    w["d"] = pd.to_datetime(w["date"]).dt.normalize()
    w = w[w.d <= B.asof]
    if p is not None:
        w = w[(w.d >= p.start) & (w.d <= p.end)]
    return w


def warranty_count(B, p):
    """Lượt bảo hành dated in p: warranty table rows, else repair warranty tickets."""
    if "warranty" in B.t:
        B.check_period(p)
        return int(len(warranty_rows(B, p)))
    return warranty_tickets(B, p)


def warranty_rate(B, p, groups=None):
    """Tỉ lệ bảo hành: phone shop = warranty visits in p / phones sold in p; repair shop = warranty tickets in p /
    paid tickets in p."""
    if "warranty" in B.t:
        return pct(warranty_count(B, p), phones_sold(B, p, groups))
    return pct(warranty_tickets(B, p), ticket_count(B, p, paid_only=True))


def warrantied_units(B, p, groups=None):
    """Phones sold in p brought back for warranty at least once up to today (by IMEI, else by order id)."""
    w = warranty_rows(B)
    li = phone_lines(B, p, groups)
    if "imei" in li.columns and "imei" in w.columns and li["imei"].notna().any():
        # one cell may hold several IMEIs ('A / B'): a qty-2 line = 2 phones; a dual-SIM phone counts once.
        back = {i for v in w.imei for i in parse_imeis(v)}
        n = 0
        for v, q in zip(li.imei, li["qty"] if "qty" in li.columns else [1] * len(li)):
            ims = parse_imeis(v)
            q = int(q) if pd.notna(q) and q > 1 else 1
            if q > 1 and len(ims) == q:  # several phones on one line, one IMEI each
                n += sum(i in back for i in ims)
            else:  # one device (possibly dual-SIM)
                n += int(any(i in back for i in ims))
        return n
    if "order_id" in w.columns and w["order_id"].notna().any():
        return int(len(set(li.order_id) & set(w.order_id.astype(str))))
    raise Unanswerable("không nối được phiếu bảo hành với máy đã bán")


def warranty_by_model(B, p):
    """Series dòng máy -> warranty visits in p (warranty product name mapped to the catalog's model spelling)."""
    w = warranty_rows(B, B.check_period(p))
    if "product_name" not in w.columns:
        raise Unanswerable("phiếu bảo hành không ghi tên máy")
    canon = {}
    if B.has("products", "product_name"):
        for n in B.products.product_name.dropna():
            canon.setdefault(_model_key(phone_model(n)), phone_model(n))
    m = w.product_name.map(lambda n: canon.get(_model_key(phone_model(n)), phone_model(n)))
    return m.value_counts()
