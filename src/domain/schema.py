"""Canonical schema every business loader must produce, plus a validator.

The loader returns a dict {table_name: DataFrame}. Every table is optional except `orders`, but a table that is
present must use these column names/types. Missing optional columns are simply absent (do NOT fabricate them).
Other useful tables that do not fit go under any other name (e.g. 'repairs', 'installments', 'shift_cash') and are
described in the loader's NOTES string.
"""
import pandas as pd

STATUSES = ("hoàn thành", "huỷ", "trả hàng", "đang giao")
PAY_METHODS = ("tiền mặt", "chuyển khoản", "ví điện tử", "thẻ", "cod", "ghi nợ", "trả góp", "sàn tmđt", "khác")

SCHEMA_DOC = """
CANONICAL TABLES (pandas DataFrames). Column names are exact. Types: str, float, bool, Timestamp (pandas datetime64).
Text values keep the original Vietnamese spelling from the file (NFC), stripped. Money is float VND.
Missing values are NaN/None. Never invent data the files do not contain: if a column has no source, omit it.

orders  -- one row per sales order / invoice / receipt (REQUIRED)
  order_id        str   order code. If the file has no order code, build one that groups the lines of one order
                        (e.g. sheet + running number), documented in NOTES.
  order_date      Timestamp  order (placement) date at midnight. Never the delivery or payment date.
  order_time      Timestamp  full date+time of order creation if a time exists (else omit the column).
  status          str   exactly one of: 'hoàn thành', 'huỷ', 'trả hàng', 'đang giao'.
                        Map source labels (completed/Đã hoàn thành/đã lấy/xong -> 'hoàn thành'; cancelled/Huỷ/cancel ->
                        'huỷ'; returned/Đổi trả/trả hàng -> 'trả hàng'; shipping/đang giao/chưa giao -> 'đang giao').
                        An order with ANY return record (return slip, negative return line, return table) is
                        'trả hàng' even if the return happened later. Empty status cell of continuation rows inherits
                        the order's first row. Shops with no status column: read the note column; no mention -> 'hoàn thành'.
  customer_id     str   customer code if the shop has customer codes; None for walk-in / no code.
  customer_name   str   customer name as written (may include phone). None/'Khách lẻ'-like for walk-in.
  customer_group  str   customer group/segment, ONLY copied from a real raw column (e.g. 'lẻ', 'sỉ', 'VIP'). Never
                        a constant you made up; omit the column when the raw data has no group.
  staff           str   salesperson / mechanic: the CANONICAL full name from the staff list (resolve nicknames like
                        'A.Đức' / 'a Đức' / 'Đức' through the staff table; keep as written when no staff list).
  staff_id        str   staff code if separate from name.
  channel         str   sales channel as written (store, zalo, sàn TMĐT, ...).
  payment_method  str   normalized: 'tiền mặt','chuyển khoản','ví điện tử','thẻ','cod','ghi nợ','trả góp','sàn tmđt','khác'
                        (map cash->tiền mặt, transfer/CK/bank->chuyển khoản, ewallet/momo/zalopay->ví điện tử,
                        debt/nợ/công nợ/mua chịu->ghi nợ). Keep raw label in payment_raw.
  payment_raw     str   raw payment label.
  goods_total     float sum of line amounts as stated on the order header (tiền hàng), if present.
  order_discount  float total order-level reduction (positive number), if present.
  voucher         float voucher / promotion amount of the order (POSITIVE number), when recorded separately.
  points_discount float money deducted by loyalty points ('Dùng n điểm'; POSITIVE number), when recorded.
  shipping_fee    float delivery fee charged to customer (positive), if present. Keep voucher, points_discount and
                        shipping_fee as SEPARATE columns; never merge them into one number.
  trade_in        float money for the customer's old device taken in ('Thu máy cũ'), deducted from what the customer
                        pays. It is NOT a purchase of goods.
  is_warranty     bool  True for warranty tickets / free warranty repairs (note says 'bảo hành', money 0).
  plate           str   vehicle licence plate (repair shops), split out of combined text.
  vehicle_model   str   vehicle model (repair shops), split out of combined text.
  vat             float VAT amount, if present.
  total_payable   float what the customer must pay for the whole order (after order discount, voucher, points and
                        trade-in; incl. shipping/VAT), if present or derivable from explicit columns.
  paid_at_purchase float money paid ON THE ORDER DATE only. NEVER a cumulative 'đã trả' / 'khách trả' / 'Da tra'
                        column that grows with later repayments (check: if it equals the sum of the payment slips it
                        is cumulative). Do NOT fill it when a `payments` table covers the payments. Debt kept only
                        in free-text notes ('nợ 130k', 'còn thiếu 73 nghìn', 'thiếu lại 456.500đ', 'nợ cả đơn',
                        'đủ'/'hết rồi' = 0 owed): paid_at_purchase = total - amount owed parsed from the note, and
                        add NO payments table.
  branch, note    str   if present.
  revenue         float ONLY for shops without a line-item table: the order's goods revenue (tiền hàng after line
                        discounts, before order discount, excl. VAT/shipping).

lines   -- one row per order line (item) (when the data has items)
  order_id        str
  line_no         float position in order if present
  product_code    str   item code if the shop has codes (else omit)
  product_name    str   item name as written on the line. If the shop gives an abbreviation sheet ('Ghi tắt',
                        'Viết tắt', 'Tên gọi khác') expand EVERY abbreviation / variant to the full catalog name and
                        code. Never a stringified pandas object (no '\n', 'dtype', 'Name:' inside).
                        Repair shops: ONE LINE PER JOB, product_name = the job text as written.
  job             str   repair shops: normalised job label of the line (e.g. 'thay nhớt', 'vá ruột', 'thay ruột').
  unit            str   unit of this sale line (as written)
  qty             float quantity in `unit` (negative only if the source says so)
  factor          float number of BASE units in one `unit` (1 if unit is the base unit). Use the shop's conversion
                        table / README. Omit only if impossible.
  qty_base        float qty * factor
  unit_price      float price per `unit` BEFORE line discount (đơn giá), if present
  line_discount   float line-level discount amount (positive), if present
  amount          float line total AFTER line discount, excl. VAT (thành tiền). If only unit_price/qty/discount are
                        given compute qty*unit_price - line_discount.
  cost_unit       float cost per `unit` written on the sale line (giá vốn lúc bán), if present
  is_fee          bool  True for non-item lines that still count in revenue (e.g. 'Phí phục vụ'). Voucher/discount
                        rows that are order-level discounts must NOT be lines: put them in orders.order_discount.
  is_topping      bool  optional, True for topping items.
  imei            str   phone shops: IMEI(s) of the line, if present. A line of qty 2 lists both: "A / B". Never
                        compare lines.imei with another table's imei: join on `devices` (one row per IMEI, filled by
                        finalize_tables from lines: order_id, line_no, product_name, imei).
  Duplicate rows identical in every cell (after stripping whitespace) within the same order are export errors:
  drop the duplicates. Lines of CANCELLED or RETURNED orders STAY in `lines` (only orders.status changes); never
  move them out. Only separate negative return lines (recorded on a later date for an earlier order) are kept out
  of `lines`: mark that order 'trả hàng' and keep those rows in a 'returns' table.

products -- item catalog
  product_code, product_name, group (nhóm hàng / danh mục), base_unit (đơn vị cơ bản), cost_base (giá vốn per base
  unit as in the catalog), price (giá bán lẻ per base unit), aliases (list[str] of other names/abbreviations),
  is_rx (bool, thuốc kê đơn), active_ingredient (hoạt chất as written), brand, size_label (Số/Size column),
  is_goods (bool: bought to resell; False for items made/prepared in shop), active (bool, still sold)
  + any other catalog columns kept with their original name.

units   -- unit conversions: product_code, product_name, unit, factor (base units per 1 `unit`), price (optional)
customers -- customer_id, customer_name, phone, gender, address, register_date (Timestamp), group (ONLY when the raw
            data has a group column), + other columns as-is
payments -- every payment record: order_id, pay_time (Timestamp; date+time if known), amount (float, >0), method,
            customer_id (if known), note. Includes debt repayments. If a payment slip covers the purchase-time payment
            too, keep it here (and do not fill orders.paid_at_purchase).
purchases -- goods receipts (phiếu nhập), one row per receipt line: receipt_id, receipt_date (Timestamp), supplier,
            product_code, product_name, unit, qty, factor, qty_base, unit_cost (per `unit`), amount (line money),
            cancelled (bool), note, lot_id, expiry (Timestamp)
returns  -- return records: order_id, return_time, product_code, product_name, qty, qty_base, amount, reason
stock    -- stock snapshot: product_code, product_name, qty_base, as_of (Timestamp of the snapshot if known), unit
stock_moves -- stock ledger if present: product_code, time, qty_base (signed: + in, - out), kind, doc_id, balance
lots     -- lot_id, product_code, product_name, receipt_id, receipt_date, expiry, qty_base_in, unit_cost_base
lot_sales -- order_id, line_no, lot_id, qty_base, qty_base_returned
price_history -- product_code, product_name, start_date (Timestamp), price (per unit), unit
expenses -- date (Timestamp), category, amount, note
deliveries -- order_id, delivery_date, trip_no, product_code, product_name, unit, qty, qty_base, vehicle, driver
debt_terms -- order_id, days, due_date
debts    -- debt book rows (sổ nợ) when not expressible as payments: order_id (must join orders.order_id, never a bare
            STT of another book), customer_name, date, amount, paid_amount, paid_date
staff    -- staff_id, staff_name (full name), aliases (list[str]: nicknames / short forms seen in the sales or
            repair book, e.g. ['A.Đức', 'a Đức', 'Đức']), commission_pct (float, 10 for 10%), start_date (Timestamp),
            + other columns (role...)
installments -- trả góp schedule, ONE ROW PER INSTALLMENT: order_id, customer_id / customer_name, due_date (Timestamp),
            amount_due, paid_amount (NaN/0 if unpaid), paid_date (Timestamp). The order has payment_method='trả góp';
            paid installments ALSO appear as `payments` rows.
warranty -- warranty claims / tickets: date (Timestamp), order_id (if linkable), imei, product_name, customer_name,
            + issue / action columns as written
cash_shifts -- shift cash reports: date (Timestamp), shift, cash_amount (+ other columns as written)
suppliers -- supplier_id, supplier_name, ...
"""

REQUIRED = {"orders": ["order_id", "order_date", "status"]}
TYPED = {
    "orders": {"order_date": "date", "order_time": "date", "goods_total": "num", "order_discount": "num",
               "shipping_fee": "num", "vat": "num", "total_payable": "num", "paid_at_purchase": "num", "revenue": "num",
               "voucher": "num", "points_discount": "num", "trade_in": "num", "is_warranty": "bool"},
    "lines": {"qty": "num", "factor": "num", "qty_base": "num", "unit_price": "num", "line_discount": "num",
              "amount": "num", "cost_unit": "num"},
    "payments": {"pay_time": "date", "amount": "num"},
    "purchases": {"receipt_date": "date", "qty": "num", "factor": "num", "qty_base": "num", "unit_cost": "num",
                  "amount": "num"},
    "products": {"cost_base": "num", "price": "num"},
    "units": {"factor": "num"},
    "customers": {"register_date": "date"},
    "staff": {"commission_pct": "num", "start_date": "date"},
    "installments": {"due_date": "date", "amount_due": "num", "paid_amount": "num", "paid_date": "date"},
    "warranty": {"date": "date"},
    "cash_shifts": {"date": "date", "cash_amount": "num"},
}


def validate(tables):
    """Return list of problems (strings). Empty list = OK."""
    errs = []
    if not isinstance(tables, dict):
        return ["loader must return a dict of DataFrames"]
    for name, df in tables.items():
        if not isinstance(df, pd.DataFrame):
            errs.append(f"table {name} is not a DataFrame")
        elif df.columns.duplicated().any():
            errs.append(f"table {name} has duplicated column names {list(df.columns[df.columns.duplicated()])}")
    if "orders" not in tables:
        return errs + ["missing required table 'orders'"]
    if errs:
        return errs
    o = tables["orders"]
    for c in REQUIRED["orders"]:
        if c not in o.columns:
            errs.append(f"orders missing column {c}")
    if errs:
        return errs
    if len(o) == 0:
        return errs + ["orders is EMPTY"]
    if "lines" in tables and len(tables["lines"]) == 0:
        errs.append("lines is EMPTY (omit the table if the shop has no item data)")
    for name, df in tables.items():
        if isinstance(df, pd.DataFrame) and len(df) == 0 and name not in ("lines",):
            errs.append(f"table {name} is EMPTY (omit it if there is no source)")
    if o["order_id"].duplicated().any():
        errs.append(f"orders.order_id not unique: {o['order_id'][o['order_id'].duplicated()].head(5).tolist()}")
    bad = set(o["status"].dropna().unique()) - set(STATUSES)
    if bad:
        errs.append(f"orders.status has values outside {STATUSES}: {sorted(map(str, bad))[:10]}")
    if o["status"].isna().any():
        errs.append(f"orders.status has {int(o['status'].isna().sum())} nulls")
    for t, cols in TYPED.items():
        if t not in tables:
            continue
        df = tables[t]
        for c, kind in cols.items():
            if c not in df.columns:
                continue
            if kind == "date" and not pd.api.types.is_datetime64_any_dtype(df[c]):
                errs.append(f"{t}.{c} must be datetime64 (got {df[c].dtype})")
            if kind == "num" and not pd.api.types.is_numeric_dtype(df[c]):
                errs.append(f"{t}.{c} must be numeric (got {df[c].dtype})")
            if kind == "bool" and not (pd.api.types.is_bool_dtype(df[c]) or df[c].dropna().isin([True, False]).all()):
                errs.append(f"{t}.{c} must be bool (got {df[c].dtype})")
    if o["order_date"].isna().any() and pd.api.types.is_datetime64_any_dtype(o["order_date"]):
        errs.append(f"orders.order_date has {int(o['order_date'].isna().sum())} unparsed (NaT) values")
    if "lines" in tables:
        li = tables["lines"]
        for c in ("order_id", "product_name", "qty", "amount"):
            if c not in li.columns:
                errs.append(f"lines missing column {c}")
        if "order_id" in li.columns:
            orphan = ~li["order_id"].isin(o["order_id"])
            if orphan.any():
                errs.append(f"{int(orphan.sum())} lines have order_id not in orders, e.g. {li.loc[orphan, 'order_id'].head(3).tolist()}")
        if "product_name" in li.columns and li["product_name"].isna().any():
            errs.append(f"lines.product_name has {int(li['product_name'].isna().sum())} nulls (subtotal/summary rows "
                        f"or voucher rows kept as lines?)")
        for c in ("qty", "amount"):
            if c in li.columns and pd.api.types.is_numeric_dtype(li[c]) and li[c].isna().any():
                errs.append(f"lines.{c} has {int(li[c].isna().sum())} NaN values")
    elif "revenue" not in o.columns:
        errs.append("no 'lines' table and no orders.revenue column")
    if "payment_method" in o.columns:
        bad = set(o["payment_method"].dropna().unique()) - set(PAY_METHODS)
        if bad:
            errs.append(f"orders.payment_method values outside {PAY_METHODS}: {sorted(map(str, bad))[:10]}")
    return errs


def summarize(tables):
    """Short stats used both for LLM self-check and for answering prompts."""
    out = []
    for name, df in tables.items():
        if not isinstance(df, pd.DataFrame):
            continue
        out.append(f"- {name}: {len(df)} rows; columns: {list(df.columns)}")
        for c in df.columns:
            s = df[c]
            if pd.api.types.is_datetime64_any_dtype(s):
                out.append(f"    {c}: {s.min()} .. {s.max()}, NaT {int(s.isna().sum())}")
            elif pd.api.types.is_bool_dtype(s):
                out.append(f"    {c}: True {int(s.sum())}")
            elif pd.api.types.is_numeric_dtype(s):
                if s.notna().any():
                    out.append(f"    {c}: min {s.min():g} max {s.max():g} sum {s.sum():g} NaN {int(s.isna().sum())}")
            else:
                vc = s.astype(str).value_counts(dropna=False)
                if len(vc) <= 12:
                    out.append(f"    {c}: " + ", ".join(f"{k!r}×{v}" for k, v in vc.items()))
                else:
                    out.append(f"    {c}: {len(vc)} distinct, e.g. {list(vc.index[:5])}")
    return "\n".join(out)


_PANDAS_REPR = ("dtype:", "Name:", "\n", "Series(", "DataFrame")
_ZERO_MEANS_MISSING = {"purchases": ("unit_cost", "amount"), "lots": ("unit_cost_base",), "products": ("cost_base",),
                       "lines": ("cost_unit",)}
_MONEY_POSITIVE = {"orders": ("voucher", "points_discount", "shipping_fee", "order_discount", "trade_in")}


def _strip_key(v):
    return v.strip() if isinstance(v, str) else v


def quality_warnings(tables):
    """Soft data-quality checks (lessons from real broken loaders). Each string is a review problem.

    Lenient by design: only checks columns/tables that are present; never requires new optional columns."""
    if not isinstance(tables, dict) or not isinstance(tables.get("orders"), pd.DataFrame):
        return []
    w, all_nan = [], []
    o = tables["orders"]
    for name, df in tables.items():
        if not isinstance(df, pd.DataFrame) or len(df) == 0:
            continue
        for c in df.columns:
            s = df[c]
            if s.isna().all():
                all_nan.append(f"{name}.{c}")
                continue
            if pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
                txt = s.dropna()
                txt = txt[txt.map(lambda v: isinstance(v, str))]
                bad = txt[txt.map(lambda v: any(k in v for k in _PANDAS_REPR))]
                if len(bad):
                    w.append(f"{name}.{c} has {len(bad)} values that look like stringified pandas objects or contain "
                             f"newlines, e.g. {bad.iloc[0][:80]!r}: take the scalar cell value (use .iloc[0] / "
                             f".first(), not str(series))")
    for t, cols in (("orders", ("customer_group", "payment_method", "channel")), ("customers", ("group",))):
        df = tables.get(t)
        if isinstance(df, pd.DataFrame) and len(df) >= 20:
            for c in cols:
                if c in df.columns and df[c].notna().all() and df[c].nunique() == 1:
                    w.append(f"{t}.{c} is the same value {df[c].iloc[0]!r} for every row: if the raw data has no such "
                             f"column this is invented data; omit the column")
    for t, cols in _ZERO_MEANS_MISSING.items():
        df = tables.get(t)
        if isinstance(df, pd.DataFrame) and len(df) >= 5:
            for c in cols:
                if c in df.columns and pd.api.types.is_numeric_dtype(df[c]) and (df[c] == 0).mean() > 0.5:
                    w.append(f"{t}.{c} is 0 in {(df[c] == 0).mean():.0%} of rows: missing values must be NaN "
                             f"(or omit the column), never 0")
    for t, cols in _MONEY_POSITIVE.items():
        df = tables.get(t)
        if isinstance(df, pd.DataFrame):
            for c in cols:
                if c in df.columns and pd.api.types.is_numeric_dtype(df[c]) and (df[c] < 0).any():
                    w.append(f"{t}.{c} has {int((df[c] < 0).sum())} negative values: store it as a positive amount")
    if "paid_at_purchase" in o.columns and isinstance(tables.get("payments"), pd.DataFrame) and len(tables["payments"]):
        pay = tables["payments"]
        if "order_id" in pay.columns and pay["order_id"].isin(o["order_id"]).any():
            od = o.set_index("order_id")["order_date"]
            pt = pay["pay_time"] if "pay_time" in pay.columns else None
            same_day = pay[pay["order_id"].isin(od.index)]
            if pt is not None and pd.api.types.is_datetime64_any_dtype(pt):
                same_day = same_day[same_day["pay_time"].dt.normalize() <= same_day["order_id"].map(od)]
            if len(same_day) > 0.2 * len(pay):
                w.append("orders.paid_at_purchase is filled although `payments` already holds payments made on the "
                         "order date: that money would be counted twice; drop paid_at_purchase (contract: do not "
                         "fill it when a payments table covers the payments)")
    n = len(o)
    if n >= 50 and "status" in o.columns:
        share = o["status"].value_counts(normalize=True)
        for st in ("trả hàng", "huỷ", "đang giao"):
            if share.get(st, 0) > 0.3:
                w.append(f"{share[st]:.0%} of orders have status {st!r}: implausible; check that a note/status cell is "
                         f"not forward-filled across order boundaries and that every raw status value is mapped")
    li = tables.get("lines")
    if isinstance(li, pd.DataFrame) and len(li) and "order_id" in li.columns:
        has_lines = o["order_id"].isin(li["order_id"])
        if n >= 20 and "status" in o.columns:
            for st in ("trả hàng", "huỷ"):
                m = o["status"] == st
                if m.sum() >= 3 and has_lines[m].mean() < 0.5 and has_lines[~m].mean() > 0.8:
                    w.append(f"{int((m & ~has_lines).sum())} of {int(m.sum())} {st!r} orders have no lines: lines of "
                             f"cancelled/returned orders must stay in `lines` (only the order status changes)")
        no_lines = int((~has_lines).sum())
        if n >= 20 and no_lines > 0.05 * n and "revenue" not in o.columns:
            w.append(f"{no_lines} of {n} orders have no lines")
        cols = [c for c in li.columns if c not in ("_row", "_src")]
        try:
            d = li[cols].map(_strip_key) if hasattr(li, "map") else li[cols].applymap(_strip_key)
            dup = int(d.duplicated().sum())
        except TypeError:  # unhashable cells (lists)
            dup = 0
        if dup:
            w.append(f"lines has {dup} rows identical in every column to another line of the same order: export "
                     f"duplicates must be dropped (strip whitespace first)")
        if {"qty", "factor", "qty_base"} <= set(li.columns):
            bad = (li["qty"] * li["factor"] - li["qty_base"]).abs() > 1e-6
            if bad.sum():
                w.append(f"lines.qty_base != qty * factor in {int(bad.sum())} rows")
        if "factor" in li.columns and "unit" in li.columns and pd.api.types.is_numeric_dtype(li["factor"]):
            per_unit = li.groupby(li["unit"].astype(str))["factor"].apply(lambda s: s.fillna(1).eq(1).all())
            if len(per_unit) >= 3 and per_unit.all():
                w.append(f"lines.factor is 1 for every unit {sorted(per_unit.index)[:8]}: check the conversion table / "
                         f"README for big units (hộp, thùng, lốc, vỉ...)")
        if "amount" in li.columns and pd.api.types.is_numeric_dtype(li["amount"]) and len(li) >= 100:
            q99 = li["amount"].abs().quantile(0.99)
            huge = li["amount"].abs() > 20 * max(q99, 1)
            if huge.sum():
                w.append(f"{int(huge.sum())} lines have amount > 20x the 99th percentile (max {li['amount'].max():,.0f}): "
                         f"subtotal / summary rows kept as lines?")
        p = tables.get("products")
        if "product_name" in li.columns:
            names = li["product_name"].dropna().astype(str)
            from .parsing import norm_key as _nk
            uniq_names = pd.Series(names.unique())
            groups = uniq_names.groupby(uniq_names.map(_nk)).size()
            if (groups > 1).sum():
                ex = uniq_names[uniq_names.map(_nk).isin(groups[groups > 1].index[:3])].tolist()
                w.append(f"{int((groups > 1).sum())} products appear under several spellings in lines.product_name "
                         f"(case/accent variants), e.g. {ex[:6]}: map every variant to ONE catalog name/code")
            if "product_code" in li.columns:
                per_code = li.dropna(subset=["product_code"]).groupby("product_code")["product_name"].nunique()
                if (per_code > 1).sum():
                    w.append(f"{int((per_code > 1).sum())} product codes have several product_name spellings in lines")
                miss = li["product_code"].isna() & li["product_name"].notna()
                if isinstance(p, pd.DataFrame) and "product_code" in p.columns and miss.mean() > 0.02:
                    w.append(f"{int(miss.sum())} lines have no product_code although a catalog exists: map name "
                             f"variants / abbreviations to the catalog code, e.g. "
                             f"{li.loc[miss, 'product_name'].astype(str).value_counts().index[:5].tolist()}")
            if isinstance(p, pd.DataFrame) and "product_name" in p.columns and len(p):
                from .parsing import norm_key
                known = set(p["product_name"].dropna().astype(str).map(norm_key))
                if "aliases" in p.columns:
                    for al in p["aliases"].dropna():
                        if isinstance(al, (list, tuple)):
                            known.update(norm_key(str(a)) for a in al)
                if "product_code" in p.columns:
                    known.update(p["product_code"].dropna().astype(str).map(norm_key))
                uniq = pd.Series(names.unique())
                unknown = uniq[~uniq.map(norm_key).isin(known)]
                if len(unknown) and len(unknown) > 0.1 * len(uniq):
                    w.append(f"{len(unknown)} of {len(uniq)} distinct lines.product_name values are not catalog "
                             f"names/aliases/codes (abbreviations or variants not expanded?), e.g. {unknown.head(6).tolist()}")
    st = tables.get("staff")
    if isinstance(st, pd.DataFrame) and "aliases" in st.columns:
        if not st["aliases"].dropna().map(lambda v: isinstance(v, (list, tuple))).all():
            w.append("staff.aliases must be a list of strings per row")
    if isinstance(st, pd.DataFrame) and "staff" in o.columns and "staff_name" in st.columns:
        known = set(st["staff_name"].dropna().astype(str))
        unk = o["staff"].dropna().astype(str)
        unk = unk[~unk.isin(known)]
        if len(unk) > 0.05 * max(1, o["staff"].notna().sum()):
            w.append(f"orders.staff has {unk.nunique()} names not in staff.staff_name (nicknames not resolved?), "
                     f"e.g. {unk.value_counts().index[:5].tolist()}")
    if all_nan:
        w.append(f"columns that are entirely NaN/None (omit columns that have no source): {', '.join(all_nan)}")
    return w


KEEP_COLUMNS = {"orders": ("order_id", "order_date", "status"), "lines": ("order_id", "product_name", "qty", "amount")}


def finalize_tables(tables):
    """Deterministic clean-up applied to every generated loader's output: drop empty optional tables and columns that
    are entirely NaN (the contract says to omit what has no source). Required columns are always kept."""
    if not isinstance(tables, dict):
        return tables
    out = {}
    for k, df in tables.items():
        if isinstance(df, pd.DataFrame):
            if k != "orders" and len(df) == 0:
                continue
            if len(df):
                keep = KEEP_COLUMNS.get(k, ())
                drop = [c for c in df.columns if c not in keep and df[c].isna().all()]
                if drop:
                    df = df.drop(columns=drop)
        out[k] = df
    return _canonical_imeis(out)


def _canonical_imeis(tables):
    """IMEI cells may list several IMEIs ('357397448735935 / 359538277412892': a line selling 2 phones, or a dual-SIM
    phone), so raw cells of lines and warranty / trade-in rows never match. Normalise every `imei` column to
    'A / B' form and add `devices`: one row per (sale line, IMEI) for joins. Idempotent."""
    from .parsing import parse_imeis
    for k, df in list(tables.items()):
        if isinstance(df, pd.DataFrame) and "imei" in df.columns and len(df) and k != "devices":
            df = df.copy()
            df["imei"] = df["imei"].map(lambda v: " / ".join(parse_imeis(v)) or None)
            tables[k] = df
    lines = tables.get("lines")
    if isinstance(lines, pd.DataFrame) and "imei" in lines.columns and lines["imei"].notna().any():
        keep = [c for c in ("order_id", "line_no", "product_name") if c in lines.columns]
        rows = [{**{c: r[c] for c in keep}, "imei": i}
                for _, r in lines[lines["imei"].notna()].iterrows() for i in parse_imeis(r["imei"])]
        tables["devices"] = pd.DataFrame(rows, columns=keep + ["imei"])
    return tables
