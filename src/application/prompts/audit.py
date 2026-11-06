"""Prompts for the independent loader auditor. It sees the README, raw profile and rulebook, never the loader code.

Text is byte-stable: responses are cached by prompt.
"""
from .loader import HELPERS_DOC

AUDIT_SYSTEM = """You are an independent data auditor. Another engineer converted a Vietnamese small business's raw exports
into tables; you must NOT trust that work. You parse the raw files yourself, as simply and literally as possible,
reading the README and the profile carefully, and compute a few reconciliation numbers. Plain vectorized pandas."""

METRICS_DOC = """
Return a dict with EXACTLY these keys (use None when the data cannot provide a metric):
  "orders_by_month_status": {"YYYY-MM": {"hoàn thành": n, "huỷ": n, "trả hàng": n, "đang giao": n}}
        number of DISTINCT sales orders / invoices / tickets by month of the order (placement) date and status.
        Status mapping: completed / đã giao / xong / no note -> 'hoàn thành'; cancelled / huỷ -> 'huỷ';
        any return (return note, return slip, 'Đã hoàn hàng', 'khách trả lại', even partial) -> 'trả hàng';
        shipping / đang giao / chưa giao / đang xử lý -> 'đang giao'. A status or note written on an order's first row
        applies to THAT order only (never forward-fill a note to later orders).
        No order code in the data: each row is its own order unless the README says how rows group into orders.
  "revenue_by_month": {"YYYY-MM": float}  rulebook §1 revenue: sum of item-line amounts after line discounts, of orders
        that are neither 'huỷ' nor 'trả hàng', by order month. Excludes order-level vouchers/points, shipping and VAT.
  "n_lines": int   number of item lines (goods/services sold) of ALL orders including cancelled and returned ones,
        after dropping exact duplicate rows within an order, repeated header rows, subtotal rows and non-item rows
        (voucher, points, shipping, discount rows). Repair shops: one line per job. None if there are no item lines.
  "n_products": int   distinct products in those item lines: by product code when the lines carry codes, else by the
        full product name after expanding abbreviations / aliases from the shop's own mapping sheet.
  "top_items": [{"name": full product name, "code": code or None, "qty_base": float}, ...]   the 5 products with the
        largest total quantity in BASE units (after unit conversion) over valid orders (not huỷ / trả hàng).
  "payments_total": float|None   sum of all separate payment / receipt records (phiếu thu, thanh toán, repayment
        rows). None when the shop has no separate payment records.
  "purchases_total": float|None  sum of goods-receipt (phiếu nhập) line money, excluding cancelled receipts. None when
        there are no purchases or no purchase prices.
  "n_dup_rows": int        exact duplicate item rows within the same order that you dropped (strip whitespace first).
  "n_subtotal_rows": int   subtotal / summary rows dropped ('Tổng ngày', 'tổng 01/05', 'Cộng tháng'...).
  "n_header_rows": int     header rows repeated inside the data that you dropped.
  "notes": str             one short paragraph: which raw tables you used and your judgement calls.
Months are 'YYYY-MM' strings; counts are ints; money is float VND.
"""


def audit_prompt(biz_id, readme, profile, rulebook):
    return f"""Write a Python module for business `{biz_id}` that defines

    def load(raw) -> dict      # returns the reconciliation metrics below (NOT tables)

{HELPERS_DOC}

# Metrics to compute
{METRICS_DOC}

# Rulebook of the competition (§1 defines valid orders and revenue)
{rulebook}

# README.md of this business
{readme}

# Automatic profile of the raw files (keys, header row, columns, formats, '!!' facts)
{profile}

# Requirements
- Use the exact `raw` keys shown in the profile. Parse every money/number/date cell with the helpers.
- Handle every '!!' fact of the profile (duplicates, repeated headers, continuation rows, sparse note columns, unit
  conversions, abbreviation sheets).
- Keep it short (< 150 lines), self-contained, and fast (< 60 s). Return ONLY one ```python code block."""


def audit_fix_prompt(error):
    return f"""Your audit module failed when run on the real data:

{error[-3000:]}

Return the FULL corrected module in one ```python block."""


def audit_recheck_prompt(discrepancies, loader_notes):
    return f"""The loader's canonical tables disagree with your metrics:

{discrepancies}

The loader's own notes (its interpretation of the data; it may be wrong, and so may you):
{loader_notes}

Re-read the README and the profile ('!!' facts, column meanings, sample rows) and verify each disputed number against
the raw data. Typical auditor mistakes: treating a column that already holds base quantities as a factor, counting
continuation rows as orders, missing a status value, keeping duplicate or non-item rows. If your script is right on
every point, reply exactly `OK`. Otherwise return the FULL corrected module in one ```python block."""
