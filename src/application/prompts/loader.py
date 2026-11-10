"""Prompts for Stage A (loader generation). Text is byte-stable: responses are cached by prompt."""
from ...domain.schema import SCHEMA_DOC

HELPERS_DOC = """
Available inside the loader module (already imported, do not re-define):
  pd, np, re
  parse_money(x) -> float|nan   any VND format: '305.000đ','1,01tr','19tr990','120k','92,286.0000',-10.000đ, numbers
  parse_number(x) -> float|nan  quantities/percents; '1 cây' -> 1, '2,5' -> 2.5
  split_qty_unit(x) -> (qty, unit|None)   '5 chai' -> (5.0,'chai')
  parse_date(x, default_year=None) -> Timestamp|NaT  Excel serials (45778 or '45778'), datetimes, 'dd/mm/yyyy',
        'yyyy-mm-dd hh:mm:ss', '1 thg 5 2025', '12 tháng 3, 2026', 'dd/mm' (needs default_year). Day-first.
  parse_time(x) -> (h,m,s)|None
  parse_imeis(x) -> tuple       IMEI cell -> all IMEIs in it ('3573...935 / 3595...892' on a qty-2 line)
  money_series(s), number_series(s), date_series(s, default_year=None)   vectorized versions
  norm_key(s)   accent/case/punctuation-insensitive key;  strip_accents(s)
  split_phone(name) -> (name_without_phone, phone|None);  is_walkin(name) -> bool ('Khách lẻ','kl','lẻ', blank...)
  table(raw, key, header_row) -> DataFrame using row `header_row` as column names (stripped strings), data below it,
        fully-empty rows dropped. Duplicate column names get suffixes '.1', '.2'.
  stack(raw, keys, header_row) -> concatenation of table(...) for several sheets/files with the same header,
        with extra columns '_src' (the key) and '_row' (row order within source).
  sheet_year(key) -> int|None   year parsed from a sheet/file name like 'T05-2025', 'Thang 02 2025', '04.2025', 'BanHang_T1_2026'
  sheet_month(key) -> int|None  month parsed from such a name
`raw` maps keys to DataFrames read with header=None (all cells raw: str / int / float / datetime / NaN).
SQLite tables are the exception: they already have their real column names.
"""

SYSTEM = """You are a senior Python data engineer. You convert messy Vietnamese small-business exports (Excel/CSV/SQLite)
into a fixed canonical schema with pandas. You are meticulous: you check every column's format, handle every variant
spelling/format shown in the profile, and never silently drop or invent data. You write plain, efficient, vectorized
pandas code (data can have 300k rows; avoid per-row Python loops over big tables except via .map on unique values)."""


def loader_prompt(biz_id, readme, profile, rulebook):
    return f"""Write a Python module for business `{biz_id}` that defines:

    def load(raw) -> dict[str, pd.DataFrame]     # canonical tables
    NOTES = \"\"\"...\"\"\"                         # facts the analyst must know when answering questions

{HELPERS_DOC}

# Canonical schema to produce
{SCHEMA_DOC}

# Rulebook of the competition (how answers are computed; your tables must make these rules computable)
{rulebook}

# README.md of this business
{readme}

# Automatic profile of the raw files (keys, header row, columns, formats, sample rows)
{profile}

# Requirements
- Use the exact `raw` keys shown in the profile. Concatenate sheets/files of the same kind (e.g. monthly sheets).
- Headers spanning two rows: use the lower (real) header row; group-label rows above are only context.
- Parse EVERY money/number/date cell with the helpers (values mix formats inside one column). Dates without a year
  ('1/5') take the year of their sheet/file (sheet_year). Check that parsed dates fall inside the sheet's month when
  the sheet is monthly; if a day/month swap is possible prefer the reading inside the sheet's month.
- Drop subtotal / summary rows (e.g. 'Tổng ngày 01/04', 'Tổng cộng', 'Cộng tháng') and any other non-data rows
  flagged with '!!' in the profile — never forward-fill an order id into them. Note family name 'Tống' is NOT 'Tổng'.
- Blank cells on continuation rows of the same order inherit the value of the order's first row — for order-level
  fields only (date, customer, status, note, payment...). Forward-fill ONLY the order key down the sheet, then take
  the other order-level fields with groupby(order_key).transform('first'). NEVER ffill a status/note/discount/
  trade-in column over the whole sheet: a sparse note ('trả lại hàng' on 29 rows) would then mark every later order.
- Map EVERY distinct raw status / note value listed in the profile explicitly with a dict (print-check that no value
  is left unmapped): 'Đã hoàn hàng'/'Hoàn trả'/'khách mang trả' -> 'trả hàng'; 'Đã giao' -> 'hoàn thành' (NOT
  'đang giao'); 'Đang xử lý'/'chờ'/'chưa giao' -> 'đang giao' (NOT 'hoàn thành'). Sanity: returned or cancelled are
  usually < 15% of orders each.
- Lines of cancelled / returned orders STAY in `lines`; only orders.status changes. The number of lines must be
  close to the number of raw item rows (minus duplicates, header and subtotal rows).
- Header rows repeated inside the data (cells equal to the column names) and subtotal rows ('TỔNG NGÀY',
  'tổng 01/05', 'Cộng tháng') must be dropped before parsing.
- Never str() a pandas Series/row into a cell (names like "product_name    Cà phê\n..." are bugs): use scalars.
- No order code in the file: if there is a per-day/per-sheet order number (STT, số phiếu...) build order_id from it;
  otherwise EACH ROW IS ITS OWN ORDER (order_id = source key + row number). Never group rows into orders by date,
  status or customer.
- Lines identical in every cell within the same order are export duplicates: drop them. Separate orders' identical
  lines are kept. Tables not organized by order: keep every row.
- Keep order-level discount/voucher/points/shipping rows out of `lines`. Store them per order as SEPARATE positive
  columns: orders.voucher, orders.points_discount ('Dùng n điểm'), orders.shipping_fee; order_discount = voucher +
  points_discount (+ other order-level discounts). Never merge shipping into a discount.
- Units: lines in big units need factor/qty_base from the shop's conversion table (and so do purchases). A numeric
  'SL quy đổi' / 'Số lượng quy đổi' column is usually ALREADY qty_base (e.g. '2 cái' -> 2), never a factor. Chained
  conversion text 'hộp | 15 vỉ' with 1 vỉ = 12 viên means factor 180 to the base unit. Name variants without a code
  must be matched to the catalog (norm_key, aliases) so they get the right factor. When qty is in a big unit, keep
  cost_unit/unit_price per THAT unit (qty * unit_price = amount).
- Abbreviation sheets ('Ghi tắt', 'Viết tắt', 'Tên gọi khác'): expand every abbreviation in sales lines to the full
  product name and code/type; also put every product (phones too) into `products` with its type as `group`.
- Missing money is NaN, never 0 (receipts without prices -> unit_cost NaN). Never invent a column: no constant
  customer_group 'lẻ' when the raw data has no group; no payment_method derived from the channel or assumed
  'tiền mặt' when the raw data has no payment column; omit all-NaN columns. Never return empty tables.
- Paid amounts: a 'Khách trả' / 'Da tra' / 'Đã trả' column on the order is often CUMULATIVE (= sum of the payment
  slips). Use payment slips as `payments` and then do NOT fill paid_at_purchase. Debt only in notes: parse the
  owed amount ('nợ 130k', 'còn thiếu 73 nghìn', 'ck 913 nghìn, thiếu lại 456.500đ', 'đưa trước 236k, còn lại ghi sổ'
  -> owed = total - 236k, 'nợ cả đơn' -> whole total, 'đủ'/'hết rồi' -> 0) and set paid_at_purchase = total - owed.
- Phone shops: 'Thu máy cũ' (trade-in) is orders.trade_in, NOT purchases. 'Trả góp' sheets -> `installments` (one row
  per installment; order payment_method 'trả góp'; paid installments also in `payments`). Debt books keyed by an
  order number must build the SAME order_id as orders (not a bare STT). Load the warranty sheet into `warranty`.
- Repair shops: one line per job (split 'Làm gì' text on ',' / '+' / ';'), product_name = job text, job = normalised
  label; split vehicle model and plate into orders.vehicle_model / orders.plate; tickets with 'bảo hành' and money 0
  -> is_warranty True; resolve mechanic nicknames (A.Đức / a Đức / Đức) to the staff list full name in orders.staff
  and give `staff` its aliases list, commission_pct and start_date.
- Use each raw column for what its header says (e.g. lines.unit is the unit column, never the product group).
- customer_id only when the shop has real customer codes. Walk-in customers -> customer_id None and keep the raw name.
- Status of an order with any return (return table, return slip, 'Đổi trả' lines, negative return lines,
  'trả hàng' note) is 'trả hàng'.
- Lines marked '!!' in the profile are deterministic facts about the raw data (duplicates, repeated headers,
  continuation rows, sparse note columns, unit-conversion text, cumulative paid columns, abbreviation sheets): handle
  each of them.
- In NOTES, write (in English or Vietnamese) everything an analyst needs: what each table covers, data date range,
  meaning of codes, which questions the data CANNOT answer (e.g. no cost price, no customer codes, no time of day,
  no purchase data), extra tables you added and their columns, and any judgement calls you made.
- The code must be self-contained (only the helpers above + pandas/numpy/re/datetime) and run in < 60 s.
Return ONLY one ```python code block."""


def audit_review_prompt(report, discrepancies, audit_code):
    return f"""Your loader runs cleanly. An INDEPENDENT auditor (who never saw your code) parsed the raw files on its own
and computed reconciliation metrics. They disagree with the metrics computed from your tables:

## Discrepancies (auditor vs your tables)
{discrepancies}

## Auditor script (for reference; it may be wrong too)
```python
{audit_code[:6000]}
```

## Execution report of your loader
{report}

For each discrepancy, check the raw data (profile, README, rulebook) and decide who is right. Typical loader bugs
behind such differences: notes/status forward-filled across orders, unmapped status values, lines of returned
orders dropped, duplicates or repeated header/subtotal rows kept, abbreviations not expanded, wrong unit factors.
If your loader is right on every point, reply exactly `OK`. Otherwise return the FULL corrected module (same file
keys and columns, targeted fixes only) in one ```python block."""


def review_prompt(report):
    return f"""Your loader was executed on the real data. Fix every problem listed. Also look for silent problems:
NaN/NaT counts that should be 0, implausible ranges (dates outside the data period, negative quantities, amounts that
do not equal qty*price-discount), statuses or payment methods mapped wrongly, duplicated orders, lines without orders,
odd order counts per month, product names with leftover junk, customers that should be walk-in, missing tables that the
raw files could provide (payments, purchases, stock, lots, price history, expenses, deliveries...).

## Execution report
{report}

If everything is correct and complete, reply exactly `OK`. Otherwise return the FULL corrected module (same file
keys and columns as before, only targeted fixes) in one ```python block."""


LIBRARY_SEED_NOTE = """NOTE: the loader below was NOT written for this business. It is the loader of a business exported from
the same template (same kind of files), reused here. When it ends with a `_DM_COLUMN_MAP` block, this business's raw
columns were renamed to the names that loader expects (per raw table: "rename" = this business's column index ->
expected name, "add" = expected columns this business lacks (left empty), "values" = raw values replaced by the
template's words, "drop_summary_rows" = subtotal rows removed). The report shows what still does not fit this business.
Make targeted fixes only: correct wrong entries of `_DM_COLUMN_MAP` (e.g. two columns swapped), add the status /
payment values this business writes differently, handle rows this business has and the template did not. Keep
everything that already works.

"""
