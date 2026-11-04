"""Prompts for Stage B (question answering). Text is byte-stable: responses are cached by prompt."""
import json

from ...domain.schema import summarize

API_DOC = r"""
# Python environment for your answer code
Already imported: pd, np, re, and every name below. `B` is the business (dm.Biz) with B.asof = today (Timestamp).
Tables: B.orders, B.lines, B.products, B.customers, B.payments, B.purchases, B.units, ... (B.t is the dict of all
tables; B.has('lines','cost_unit') checks presence). Extra columns added by the library:
  B.orders.ckey  customer key per rulebook §3 (customer code, or 'C:'+normalized name; None = walk-in, never counted)
  B.lines.pkey   product key (product code, or 'N:'+normalized name); B.lines also carries order_date, order_time,
                 status, customer_id/ckey, staff, channel, payment_method copied from orders; is_fee marks 'Phí phục vụ'.
B.data_start / B.data_end: first/last order date in the data.

## Periods (inclusive day ranges; Period has .start .end .days)
day(d) days(a,b) month(y,m) month_noyear(m, B.asof) quarter(y,q) quarter_noyear(q, B.asof) year(y)
today(B.asof) yesterday(B.asof) this_month(B.asof) prev_month_same_days(B.asof) last_month(B.asof)
this_week(B.asof) last_week(B.asof) last_n_days(B.asof, n) ytd(B.asof) until(x)  tet(Y) before_tet(Y)
prev_period(p) (same-length preceding period; whole months -> previous months)   p.shift_years(-1) (cùng kỳ năm trước)
weekday_count(p, wd)  (wd 0=Mon..6=Sun)
Rulebook: "tháng này so với tháng trước" = this_month vs prev_month_same_days. "Tuần rồi/tuần trước" = last_week.
"N ngày gần nhất" = last_n_days. Ca sáng 06:00–13:59, ca chiều 14:00–21:59 by order_time.

## Selections (period-checked; raise Unanswerable if the period is fully outside the data; clipped at today)
B.orders_in(p, valid=True)   valid = not cancelled and not returned (§1). valid=False -> every status.
B.lines_in(p, valid=True, items_only=False)  items_only drops 'Phí phục vụ' fee lines.
B.order_revenue(p)           Series order_id -> revenue of valid orders.
B.check_period(p)            validates & clips a period.
B.find_product(text) -> pkey (fuzzy, accent-insensitive; uses catalog names, aliases, codes, line names)
B.find_customer(text) -> ckey;  B.products_in_group(group_name) -> set of pkeys (exact group name)
B.product_name(pkey) / B.customer_name(ckey) -> display name; B.product_code(pkey)
unit_factor(B, pkey, unit) -> base units per `unit`

## Metrics (all follow the rulebook defaults)
revenue(B, p, products=None, group=None, customer=None, staff=None, payment=None, channel=None, shift=None,
        order_filter=None, line_filter=None, customer_group=None)   -> float  (§1; payment uses normalized
        payment_method values: 'tiền mặt','chuyển khoản','ví điện tử','thẻ','cod','ghi nợ','trả góp')
   ALWAYS compute revenue / tiền bán / tiền hàng with revenue() (sum of line amounts of valid orders). NEVER use
   total_payable / goods_total / payments for revenue: they include shipping, VAT or order discounts.
order_count(B, p, customer=, staff=, payment=, shift=, products=)  -> int
avg_order_value(B, p, ...) -> int (rounded half-up to đồng)
cancel_rate(B, p) -> percent;  cancelled_count(B, p) -> int
daily_revenue(B, p) -> Series date->revenue;  monthly_revenue(B, p) -> Series Period('M')->revenue
product_qty(B, p, by='qty_base'|'amount'|'orders'|'profit', group=None) -> Series pkey->value (items only)
top_products(B, p, k, by='qty_base', ascending=False, group=None, names=True) -> list of names (ties by code)
customer_metric(B, p, by='revenue'|'orders'|'days'|'aov'|'cancelled') -> Series ckey->value (walk-ins excluded)
top_customers(B, p, k, by='revenue', names=True, min_orders=None)
customers_bought(B, p) -> set of ckeys;  staff_metric(B, p, by='revenue'|'orders'|'days') -> Series staff->value
rank(series, k=None, ascending=False) -> keys sorted by value desc, ties by key asc
total_debt(B, x=None)  debt_by_order(B, x)  debt_by_customer(B, x) -> Series ckey->debt  debt_age(B, x)
new_debt(B, p, customer=None)  repayments(B, p, customer=None)
purchases_in(B, p) (non-cancelled receipt lines, with pkey)  purchase_total(B, p)
avg_purchase_price(B, pkey, p, unit=None)  sold_qty_base(B, pkey, p)  stock_at(B, x, pkey=None)
big_unit_split(qty_base, factor) -> [whole big units, leftover base units]
price_on(B, pkey, d) -> selling price per BASE unit on day d (before line discount, all order statuses)
price_increase_dates(B, pkey) -> Series date->new price;  price_increase_effect(B, pkey, n, d=None, new_price=None)
unsold_products(B, p) (mặt hàng ế, sorted by code);  out_of_stock(B, x) (goods with stock 0 end of day x)
inventory_value(B, x);  purchased_qty_base(B, pkey, p)
pct(part, whole) -> 2-dec percent;  pct_change(cur, base);  money(x) -> int đồng half-up;  round_half_up(x, nd)

## Output
Finish with exactly one call:  answer(type, value)  where type is number|percent|string|date|boolean|list|table.
  date -> 'YYYY-MM-DD' or 'YYYY-MM' for month questions; list -> python list (ordered); table -> {"columns":[...],
  "rows":[[...],...]} (first column = object name, then measures in the order asked).
  Names must be copied from the data (use B.product_name / B.customer_name).
If the data cannot answer: raise Unanswerable("reason")  (missing info, period fully outside data, etc.).
"""

SYSTEM = """You are DataMate, an expert data analyst for Vietnamese small shops. For each question you write a short,
correct Python program over the shop's canonical tables using the provided rules library. You read questions written
in casual Vietnamese (no accents, typos, teen-code: dthu=doanh thu, bn/bnhiu=bao nhiêu, hqua=hôm qua, th=tháng,
z/vậy, ko/hok=không, dc/đc=được, sp=sản phẩm, đh=đơn hàng, nv=nhân viên, kh=khách hàng ...).
Always apply the rulebook defaults unless the question says otherwise. Prefer library helpers over re-implementing
rules. Never guess a value that the data does not contain: raise Unanswerable instead."""


def business_context(biz_id, readme, notes, tables):
    return f"""# Business {biz_id}
## README
{readme}

## Loader NOTES (how raw files were mapped)
{notes}

## Canonical tables (summary)
{summarize(tables)}
"""


def _questions_block(qs):
    return "\n".join(json.dumps({"id": q["id"], "as_of_date": q["as_of_date"], "question": q["question"]},
                                ensure_ascii=False) for q in qs)


def _examples_block(examples):
    if not examples:
        return ""
    s = ["# Solved examples from other shops (question -> verified code)"]
    for e in examples:
        s.append(f"Q: {e['question']}  (as_of {e['as_of_date']})\n```python\n{e['code'].strip()}\n```")
    return "\n".join(s)


def batch_prompt(ctx, rulebook, qs, examples):
    return f"""{API_DOC}

# Rulebook (defaults; the question wins when it says otherwise)
{rulebook}

{ctx}

{_examples_block(examples)}

# Questions
{_questions_block(qs)}

For EACH question write a Python program (B.asof is already set to that question's as_of_date). Think about which
rule applies, which period, which filters, the answer type and exact output format. Return a JSON object mapping
question id -> code string, inside one ```json block. Nothing else."""


def fix_prompt(ctx, rulebook, q, code, error, examples):
    return f"""{API_DOC}

# Rulebook
{rulebook}

{ctx}

{_examples_block(examples)}

# Question
{json.dumps(q, ensure_ascii=False)}

# Your previous code
```python
{code}
```
# It failed / looked wrong:
{error}

Write a corrected program. Return only one ```python block."""
