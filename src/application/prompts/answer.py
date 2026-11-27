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
holiday(Y, m, d) (dịp 14/2, 8/3, 20/10, 20/11: 3 days before .. the day)  days_before(p, n) (N ngày trước đó)
rainy_season(Y) (05..11/Y)  dry_season(Y) (12/Y-1 .. 04/Y)  trend_months(Y, m, n=3) (n whole months ending m/Y)
"Trung bình mỗi ngày" of a season / occasion / weekday = total / calendar days of that range (p.days, weekday_count).
Rulebook: "tháng này so với tháng trước" = this_month vs prev_month_same_days. "Tuần rồi/tuần trước" = last_week.
"N ngày gần nhất" = last_n_days. Ca sáng 06:00–13:59, ca chiều 14:00–21:59 by order_time.

## Selections (period-checked; raise Unanswerable if the period is fully outside the data; clipped at today)
B.orders_in(p, valid=True)   valid = the orders the rulebook counts (§1): statuses in VALID (read the rulebook: one
                             rulebook drops returned orders, another counts them). valid=False -> every status.
B.lines_in(p, valid=True, items_only=False)  items_only drops 'Phí phục vụ' fee lines.
B.order_revenue(p)           Series order_id -> revenue of valid orders.
B.check_period(p)            validates & clips a period.
B.find_product(text) -> pkey (fuzzy, accent-insensitive, Vietnamese synonyms lạc=đậu phộng, lợn=heo, rán=chiên...)
B.find_products(text) -> set of pkeys whose name contains every word of text (e.g. all 'iPhone 13' variants)
B.find_customer(text) -> ckey;  B.products_in_group(group_name) -> set of pkeys (exact group name)
B.product_name(pkey) / B.customer_name(ckey) -> display name; B.product_code(pkey)
unit_factor(B, pkey, unit) -> base units per `unit`

## Metrics (all follow the rulebook defaults; prefer these helpers over hand-written pandas)
revenue(B, p, products=None, group=None, customer=None, staff=None, payment=None, channel=None, shift=None,
        order_filter=None, line_filter=None, customer_group=None)   -> float  (§1; payment uses normalized
        payment_method values: 'tiền mặt','chuyển khoản','ví điện tử','thẻ','cod','ghi nợ','trả góp')
   ALWAYS compute revenue / tiền bán / tiền hàng with revenue() (sum of line amounts of valid orders). NEVER use
   total_payable / goods_total / payments for revenue: they include shipping, VAT or order discounts.
order_count(B, p, **same filters as revenue)  avg_order_value(B, p, **same filters) -> int đồng (rev/orders)
   shift='sáng'|'chiều' raises Unanswerable when order_time has no time of day. customer_group falls back to
   customers.group; walk-ins belong to no group (share denominator = revenue(B, p) of the whole shop).
count_orders_at_least(B, p, X) (đơn có doanh thu từ X trở lên)  count_days_at_least(B, p, X)
cancel_rate(B, p) -> percent;  cancelled_count(B, p) -> int
daily_revenue(B, p) -> Series date->revenue;  daily_orders(B, p);  monthly_revenue(B, p) -> Series Period('M')
best_month(B, [month(..),...], by='revenue') -> 'YYYY-MM' (tháng nào bán nhiều tiền nhất; answer type date)
busiest_day(B, p, by='orders'|'revenue') -> 'YYYY-MM-DD' (ngày đắt khách = most orders; nhiều tiền = 'revenue')
peak_hour(B, p) -> int start hour of the 1-hour slot with most orders (giờ cao điểm, type number)
weekday_avg(B, p, wd, by='orders'|'revenue'|'qty_base') (trung bình mỗi thứ X: / number of weekday wd in p)
product_qty(B, p, by='qty_base'|'amount'|'orders'|'profit', group=None) -> Series pkey->value (items only)
top_products(B, p, k, by='qty_base', ascending=False, group=None, names=True) -> list of names (ties by code)
popular_product(B, p) (ưa chuộng = in most orders)
unit_qty(B, p, unit, group=None) ("bán được bao nhiêu <đơn vị>": qty_base of items whose BASE unit is unit)
customer_metric(B, p, by='revenue'|'orders'|'days'|'aov'|'cancelled') -> Series ckey->value (walk-ins excluded)
top_customers(B, p, k, by='revenue', names=True, min_orders=None);  customers_bought(B, p) -> set of ckeys
loyal_customer(B, p) (trung thành: most buying days)  big_spender(B, p) (sộp: max AOV, >=3 orders)
fickle_customer(B, p) (hay đổi ý: most cancelled orders)
staff_metric(B, p, by='revenue'|'orders'|'days'|'commission') -> Series staff->value
top_staff(B, p, by='revenue'|'orders'|'days') (bán giỏi = revenue; nhiều phiếu/lượt = orders; chăm chỉ = days,
   warranty tickets included) -> canonical staff name;  staff_display(B, s);  staff_attr(B, 'commission_pct')
commission(B, p, staff) / commission_table(B, p) (hoa hồng = commission_pct% x staff revenue in p, desc)
rank(series, k=None, ascending=False, tie=None) -> keys sorted by value desc, ties by key asc
gross_profit(B, p) (lãi gộp = revenue - qty x cost_unit on sale lines)  most_profitable(B, p) (hàng lời nhất)
net_profit(B, month(y,m)) (lãi ròng = gross profit - every expense of the month)  expenses_total(B, p)
## Debt (§4): payments rows = dated payments; money on/before the order date = paid at purchase, later = repayment
total_debt(B, x)  debt_by_order(B, x)  debt_by_customer(B, x) -> Series ckey->debt  debtor_count(B, x)
debt_table(B, x, k) -> table [khach_hang, so_tien_no] top-k  debt_age(B, x)  debt_age_buckets(B, x, (7,15))
   -> [0–7, 8–15, >15]   debt_older_than(B, x, 7) (tuổi nợ quá 7 ngày)
new_debt(B, p, customer=None)  repayments(B, p, customer=None)  (credit = 'ghi nợ' and 'trả góp' orders)
due_orders(B, p=None, after=None) (debt_terms: orders due in p / due strictly after day `after`)
installments: installment_remaining(B, x, customer=None) (incl. not yet due)  installment_overdue(B, x, customer)
   (due strictly before x, unpaid)  overdue_customers(B, x)  installments_due_count(B, ckey, x) (due <= x)
## Purchases, stock, lots
purchases_in(B, p) (non-cancelled receipt lines, with pkey)  purchase_total(B, p, supplier=None)
main_supplier(B, p) (nhà cung cấp chính = most receipts)  top_supplier(B, p) (most money)  supplier_name(B, code)
avg_purchase_price(B, pkey, p, unit=None)  sold_qty_base(B, pkey, p)  stock_at(B, x, pkey=None)
big_unit_split(qty_base, factor) -> [whole big units, leftover base units]
price_on(B, pkey, d) -> selling price per BASE unit on day d (before line discount, all order statuses)
price_increase_dates(B, pkey) -> Series date->new price;  price_increase_effect(B, pkey, n, d=None, new_price=None)
unsold_products(B, p) (mặt hàng ế, sorted by code);  out_of_stock(B, x) (goods with stock 0 end of day x)
inventory_value(B, x);  purchased_qty_base(B, pkey, p)
lot_stock(B, x) (lots with remaining qty `rem`)  expiring_lots(B, n) / (start=, end=) (expiry in [today, today+n])
expiring_value(B, n) (rem x the lot's own unit_cost_base)  expiring_products(B, n) (earliest expiry, then code)
nearest_expiry(B, pkey) -> 'YYYY-MM-DD' (lot in stock, not expired)
## Operations
delivery_trips(B, p) (distinct order+trip dated in p, up to today)  multi_trip_orders(B, p, 2) (orders placed in p)
delivered_qty(B, pkey, p) (orders placed in p, delivered up to today)
cash_collected(B, p, shift=None) (cash payments by payment time, repayments included)  cash_shift_report(B, p, shift)
## Industry (raise Unanswerable when the shop lacks the columns)
coffee: size_qty(B, p, 'M') (names ending '(M)', case-insensitive)
pharmacy: rx_products(B, rx=True) -> pkeys (rx=False: không kê đơn); ingredient_products(B, 'Paracetamol') (exact)
   -> use with revenue(B, p, products=...)
mẹ & bé: order_extra(B, p, 'voucher'|'points_discount'|'shipping_fee') (positive, valid orders)
   catalog_qty(B, p, 'brand', group='Sữa bột', size_label='2') -> Series value->qty_base
   attr_qty(B, p, 'size_label', 'XL', group=None)  attr_share(B, p, 'brand'|'size_label', value, group='Bỉm tã')
   new_members(B, p) (customers.register_date in p)
repair: ticket_count(B, p, staff=None, paid_only=False) (warranty included)  warranty_tickets(B, p)
   avg_ticket_value(B, p) (/ paid tickets)  warranty_rate(B, p)  job_tickets(B, p, 'thay nhớt'|'nhớt láp'|'vá'|
   'thay ruột'|'sửa điện'...) (paid tickets; 'nhớt' = engine oil, 'ruột' = replace tube, điện excl. bulbs/battery)
   vehicle_count(B, p, model=None) (distinct plates)  regular_vehicles(B, p) (>= 2 paid tickets)  model_revenue(B, p)
phone: phone_model(name) (before '…GB')  phone_brand(name) (iPhone -> Apple)  phone_lines(B, p) (+model, brand)
   phones_sold(B, p)  payable_total(B, p) (khách phải trả)  trade_in_total(B, p)  warranty_count(B, p)
   warranty_rate(B, p) (visits / phones sold)  warrantied_units(B, p)  warranty_by_model(B, p)
pct(part, whole) -> 2-dec percent;  pct_change(cur, base);  money(x) -> int đồng half-up;  round_half_up(x, nd)

## Output
Finish with exactly one call:  answer(type, value)  where type is number|percent|string|date|boolean|list|table.
  date -> 'YYYY-MM-DD' or 'YYYY-MM' for month questions; list -> python list (ordered); table -> {"columns":[...],
  "rows":[[...],...]} (first column = object name, then measures in the order asked).
  Names must be copied from the data (use B.product_name / B.customer_name).
If the data cannot answer: raise Unanswerable("reason")  (missing info, period fully outside data, etc.); when the
question's premise is false (see the policy) the reason starts with "PREMISE:".
"""

SYSTEM = """You are DataMate, an expert data analyst for Vietnamese small shops. For each question you write a short,
correct Python program over the shop's canonical tables using the provided rules library. You read questions written
in casual Vietnamese (no accents, typos, teen-code: dthu=doanh thu, bn/bnhiu=bao nhiêu, hqua=hôm qua, th=tháng,
z/vậy, ko/hok=không, dc/đc=được, sp=sản phẩm, đh=đơn hàng, nv=nhân viên, kh=khách hàng, mô/chi=nào/gì ...).
Always apply the rulebook defaults unless the question says otherwise. Prefer library helpers over re-implementing
rules. Never guess a value that the data does not contain. Scoring: +1 correct, -1 wrong, 0 abstain, so a wrong
answer is worse than abstaining."""

RAW_DOC = """
## Raw files (use them to bypass a canonical table that is wrong or lacks a column)
RAW: read-only dict raw key -> DataFrame read with header=None (cells exactly as in the file). Keys: "<file>" for csv,
"<file>::<sheet>" for Excel, "<file>::<table>" for SQLite (SQLite frames keep their column names). README: the
shop's README text. Loader helpers are available too: table(RAW, key, header_row) -> frame with that row as header
(blank -> NaN, empty rows dropped); stack(RAW, keys, header_row) concatenates same-header sheets (adds _src, _row);
sheet_year(key), sheet_month(key); parse_money, parse_number, parse_date, parse_time, split_qty_unit, money_series,
number_series, date_series, norm_key, strip_accents, split_phone, is_walkin, parse_imeis (IMEI cell -> tuple). An IMEI
cell may list several phones ("A / B" on a qty-2 line): match IMEIs through B.devices (one row per IMEI), never
lines.imei.isin(...).
Use RAW only when the canonical result is clearly wrong (implausible, contradicts the raw overview, or the loader
NOTES show a mistake). Apply the same rulebook rules on raw data: counted orders only (statuses in VALID), one count per identical line of
the same order, drop repeated header / subtotal rows, forward-fill order fields only inside one order.
Anything you print(...) is shown to the reviewer.
"""

POLICY = """
# Judgement policy
- "unanswerable" (raise Unanswerable("reason")) when the shop's data truly lacks the information: customer
  gender / address / age, reasons or motives (why goods were returned), anything no file records, or a period lying
  ENTIRELY outside the data range. A period only partly inside the data is computed on the part that has data.
- Also "unanswerable": judgement words the rulebook does NOT define, e.g. "thân thiện", "khó tính", "uy tín",
  "đáng tin cậy", "trung thực", "ngon nhất", "chất lượng (tốt nhất)", "lành nghề". Search THIS rulebook first: a term
  it defines (the public rulebook's ranking section defines e.g. khách trung thành / sộp / hay đổi ý, mặt hàng được
  ưa chuộng, nhân viên / thợ chăm chỉ, ngày đắt khách, giờ cao điểm, hàng lời nhất, nhà cung cấp chính) must be
  computed exactly as defined there, never answered unanswerable.
- A lookup that finds nothing is first YOUR bug: fix the matching (accents, abbreviations, nicknames, synonyms,
  codes, phone formats, RAW) before concluding anything.
- FALSE PREMISE (rulebook section "Không trả lời được"): many questions take a fact for granted — a person, class, room,
  department, product or slip; an event on a date ("giao ngày X", "nghỉ phép năm từ ...", "chuộc", "thanh lý",
  "huỷ", "thay đồng hồ tháng M"); a status. Before computing, CHECK that fact in the data (print the evidence).
  If, after a careful accent-insensitive search, the entity does not exist, the event happened on another date or
  with another type / status, or the name fits two or more different people equally: raise
  Unanswerable("PREMISE: <what the data shows instead>"). Never answer 0 for an entity that does not exist.
  A real entity that simply had no activity in a period inside the data range is 0, not unanswerable.
- Abstain with answer('abstain') when you estimate the chance your answer is right below 50%. Do not abstain on
  routine questions the library answers directly.
- Industry rules: find the shop's industry in the README (cà phê, nhà thuốc, vật liệu xây dựng, mẹ và bé, sửa xe,
  điện thoại, or a new one). The rulebook's industry section overrides the general rules for that industry; re-read
  it for questions on sizes, toppings, prescription drugs, expiry lots, deliveries, vouchers / points / shipping,
  repair tickets / warranty / commission, trade-ins / installments / phone models / brands, and so on.
- Answer shape cues: 'tháng nào' -> date 'YYYY-MM'; 'ngày nào / hôm nào' -> date 'YYYY-MM-DD'; '%' / 'phần trăm' /
  'tỉ lệ' -> percent; 'top k' / 'k mặt hàng nào' -> list of k names; 'liệt kê' -> list; 'mỗi người / từng thợ ...
  bao nhiêu', 'bảng', 'kèm số nợ' -> table; several values asked together ('lần lượt', 'mỗi tháng', 'X bao nhiêu,
  Y bao nhiêu') -> list in the asked order; 'có / đúng ... không' -> boolean.
"""


def raw_overview(raw, max_keys=40, rows=3, width=220):
    """Short view of every raw file/sheet: key, shape and its first non-empty rows."""
    if not raw:
        return ""
    out = ["## Raw files overview (RAW[key]; header=None)"]
    for i, (k, df) in enumerate(raw.items()):
        if i >= max_keys:
            out.append(f"... {len(raw) - max_keys} more keys")
            break
        out.append(f"- {k!r}: {df.shape[0]} rows x {df.shape[1]} cols")
        shown = 0
        for r in df.itertuples(index=False):
            cells = [str(c).strip() for c in r if str(c).strip() not in ("", "nan", "None", "NaT")]
            if not cells:
                continue
            out.append("    " + " | ".join(cells)[:width])
            shown += 1
            if shown >= rows:
                break
    return "\n".join(out)


def business_context(biz_id, readme, notes, tables, raw=None, free=False):
    if free:
        from ...domain.free_business import free_summary
        return f"""# Business {biz_id}
## README
{readme}

## Loader NOTES (B.notes: what each clean table / column means, quirks already handled)
{notes}

## Clean tables (summary)
{free_summary(tables)}

{raw_overview(raw, rows=4)}
"""
    return f"""# Business {biz_id}
## README
{readme}

## Loader NOTES (how raw files were mapped)
{notes}

## Canonical tables (summary)
{summarize(tables)}

{raw_overview(raw)}
"""


def _questions_block(qs):
    return "\n".join(json.dumps({"id": q["id"], "as_of_date": q["as_of_date"], "question": q["question"]},
                                ensure_ascii=False) for q in qs)


def _examples_block(examples):
    if not examples:
        return ""
    s = ["# Solved examples from other shops (question -> verified code; adapt names, groups and periods)"]
    for e in examples:
        s.append(f"Q: {e['question']}  (as_of {e['as_of_date']})\n```python\n{e['code'].strip()}\n```")
    return "\n".join(s)


def batch_prompt(ctx, rulebook, qs, examples, api_doc=None):
    return f"""{api_doc or API_DOC}
{RAW_DOC}
# Rulebook (defaults; the question wins when it says otherwise)
{rulebook}
{POLICY}
{ctx}

{_examples_block(examples)}

# Questions
{_questions_block(qs)}

For EACH question write a Python program (B.asof is already set to that question's as_of_date). Think about which
rule applies, which period, which filters, the answer type and exact output format. Return a JSON object mapping
question id -> code string, inside one ```json block. Nothing else."""


def _review_item(it):
    s = [f"## {it['id']}  (as_of {it['as_of_date']})", f"Q: {it['question']}", "```python", (it.get("code") or "").strip(),
         "```", f"RESULT: {it['result']}"]
    if it.get("stdout"):
        s.append(f"PRINTED: {it['stdout']}")
    for n, a in enumerate(it.get("alts") or [], 1):
        s += [f"ALT {n} (another analyst's program):", "```python", (a.get("code") or "").strip(), "```",
              f"ALT {n} RESULT: {a['result']}"]
    if it.get("flags"):
        s.append("FLAGS (must be addressed): " + " || ".join(it["flags"]))
    return "\n".join(s)


def review_prompt(ctx, rulebook, items, examples, api_doc=None):
    """items: [{id, as_of_date, question, code, result, stdout?, flags: [str]}]"""
    return f"""{api_doc or API_DOC}
{RAW_DOC}
# Rulebook (defaults; the question wins when it says otherwise)
{rulebook}
{POLICY}
{ctx}

{_examples_block(examples)}

# Review of executed programs
Each program below was executed; its result and automatic sanity flags are shown ([3] = almost surely wrong,
[2] = suspicious, [1] = check). Act as a careful senior analyst:
1. For each question check the result answers EXACTLY what was asked: period, filters, the rulebook rule (and the
   industry rule), unit, answer type and format. Is the value plausible for this shop (compare with the table
   summary and the raw overview)? 0, empty lists, huge or negative numbers usually mean a wrong filter, a failed name
   match or a broken canonical table.
2. Fix every flagged program, and any unflagged one you find wrong. If a canonical table is broken, compute from
   RAW. If the data truly lacks the information, or the question uses a term the rulebook does not define, raise
   Unanswerable. If you cannot reach >50% confidence, the revised program calls answer('abstain').
3. When ALT programs are shown, the analysts disagree: work out which reading follows the question and the
   rulebook (period, filters, valid orders, units, the as-of date), then return that program (revised if needed).
   Tables in B are already cut at the as-of date (rows dated later are hidden); RAW is NOT, so a program reading RAW
   must drop rows after B.asof itself.
4. Leave correct programs alone.

{chr(10).join(_review_item(it) for it in items)}

Return a JSON object inside one ```json block. Keys: question ids. Values: the complete revised program, or the
string "KEEP" when you are confident the current result is right. EVERY question with a [2] or [3] flag must appear
with either a revised program or "KEEP" (flags quote the likely cause: usually follow them). Unflagged questions
appear only if you revise them. Nothing else."""
