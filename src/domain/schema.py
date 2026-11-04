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
  customer_group  str   customer group/segment column if any (e.g. 'lẻ', 'sỉ', 'VIP').
  staff           str   salesperson / staff name or code as written.
  staff_id        str   staff code if separate from name.
  channel         str   sales channel as written (store, zalo, sàn TMĐT, ...).
  payment_method  str   normalized: 'tiền mặt','chuyển khoản','ví điện tử','thẻ','cod','ghi nợ','trả góp','sàn tmđt','khác'
                        (map cash->tiền mặt, transfer/CK/bank->chuyển khoản, ewallet/momo/zalopay->ví điện tử,
                        debt/nợ/công nợ/mua chịu->ghi nợ). Keep raw label in payment_raw.
  payment_raw     str   raw payment label.
  goods_total     float sum of line amounts as stated on the order header (tiền hàng), if present.
  order_discount  float order-level discount / voucher (positive number), if present.
  shipping_fee    float delivery fee charged to customer, if present.
  vat             float VAT amount, if present.
  total_payable   float what the customer must pay for the whole order (after order discount, incl. shipping/VAT),
                        if present or derivable from explicit columns.
  paid_at_purchase float amount paid at purchase time, ONLY if the shop records it on the order and the `payments`
                        table does NOT already contain that payment.
  branch, note    str   if present.
  revenue         float ONLY for shops without a line-item table: the order's goods revenue (tiền hàng after line
                        discounts, before order discount, excl. VAT/shipping).

lines   -- one row per order line (item) (when the data has items)
  order_id        str
  line_no         float position in order if present
  product_code    str   item code if the shop has codes (else omit)
  product_name    str   item name as written on the line (expand abbreviations if the shop gives a mapping)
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
  Duplicate rows identical in every cell within the same order are export errors: drop the duplicates.
  Return lines (negative lines recorded on a later date for an earlier order) must NOT be kept as lines:
  instead mark that order status 'trả hàng' and keep the details in a 'returns' table.

products -- item catalog
  product_code, product_name, group (nhóm hàng / danh mục), base_unit (đơn vị cơ bản), cost_base (giá vốn per base
  unit as in the catalog), price (giá bán lẻ per base unit), aliases (list[str] of other names/abbreviations),
  is_rx (bool, thuốc kê đơn), active_ingredient (hoạt chất as written), brand, size_label (Số/Size column),
  is_goods (bool: bought to resell; False for items made/prepared in shop), active (bool, still sold)
  + any other catalog columns kept with their original name.

units   -- unit conversions: product_code, product_name, unit, factor (base units per 1 `unit`), price (optional)
customers -- customer_id, customer_name, phone, group, address, register_date (Timestamp), + other columns as-is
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
staff    -- staff_id, staff_name, + other columns (role, start date, commission...)
suppliers -- supplier_id, supplier_name, ...
"""

REQUIRED = {"orders": ["order_id", "order_date", "status"]}
TYPED = {
    "orders": {"order_date": "date", "order_time": "date", "goods_total": "num", "order_discount": "num",
               "shipping_fee": "num", "vat": "num", "total_payable": "num", "paid_at_purchase": "num", "revenue": "num"},
    "lines": {"qty": "num", "factor": "num", "qty_base": "num", "unit_price": "num", "line_discount": "num",
              "amount": "num", "cost_unit": "num"},
    "payments": {"pay_time": "date", "amount": "num"},
    "purchases": {"receipt_date": "date", "qty": "num", "factor": "num", "qty_base": "num", "unit_cost": "num",
                  "amount": "num"},
    "products": {"cost_base": "num", "price": "num"},
    "units": {"factor": "num"},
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
