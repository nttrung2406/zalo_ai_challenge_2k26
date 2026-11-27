"""Prompts for businesses that are not order / item-line shops (free-form mode). Byte-stable: cached by prompt."""
from .loader import HELPERS_DOC

SYSTEM = """You are a senior Python data engineer and analyst. You turn messy Vietnamese small-business and household
records (Excel/CSV/SQLite: ledgers, grade books, timesheets, rental books, pawn books, order books...) into clean,
tidy pandas tables that make every question about them easy and exact. You check every column's formats, handle every
variant spelling shown in the profile, and never silently drop or invent data."""

EXTRA_HELPERS = """
  parse_money also reads informal units (rulebook "Cách ghi trong file" / "Từ ngữ"): '3 củ 5 xị' (củ = 1 triệu, xị / lít = 100 nghìn),
        '3 củ rưỡi', '6 lít 5', '2🍠9', '50 cá', '120 cành' (cá / cành = 1 nghìn), '1m077', '2tr100', '1,05tr'.
  parse_date also reads 'T1/25' (= day 25 of month 1, with default_year), 'Thứ ba, 01/07/2025', 'T6 02/01', 'CN 5/1'.
  parse_lunar(note, ref=None, year=None) -> Timestamp|NaT  lunar date in a note -> solar date via calendar.csv:
        'rằm tháng Giêng', 'giao 17/4 âm', '6/7 ÂL', 'mùng 2 tháng Chạp'; ref = a solar date it must not precede
        (e.g. the order date). lunar_to_solar(lunar_year, month, day, leap=False) -> Timestamp.
  summary_row_mask(df, header_row) -> bool Series of subtotal / repeated-header rows of a header=None frame.
"""


def classify_prompt(biz_id, readme, overview):
    return f"""Decide how business `{biz_id}` should be modelled.

"sales": a shop whose main records are SALES ORDERS with item lines (goods or services sold to customers: order id or
receipt / bill, date, product, quantity, price/amount), possibly with customers, purchases, stock, payments, debts.
Florists, bakeries, pharmacies, online shops, grocery / beer shops, building-material shops, restaurants, salons,
repair shops, wholesale stalls selling to partners are "sales".
"other": the main records are NOT sales orders: a personal / household spending ledger or bank statements, school
grade books / attendance / tuition, HR timesheets / payroll / leave, boarding-house rooms and meter readings,
a pawn book (loans and interest), rental slips (wedding dresses, equipment) and similar.

# README
{readme}

# Raw files (key, shape, first rows)
{overview}

Reply with one JSON object only: {{"kind": "sales" | "other", "industry": "<short Vietnamese industry name>",
"why": "<one sentence>"}}"""


def free_loader_prompt(biz_id, readme, profile, rulebook):
    return f"""Write a Python module for business `{biz_id}` that defines:

    def load(raw) -> dict[str, pd.DataFrame]     # tidy tables, named in English snake_case
    NOTES = \"\"\"...\"\"\"                         # what each table / column means + every data quirk you handled

{HELPERS_DOC}{EXTRA_HELPERS}
# Rulebook of the competition (how answers are computed; section "Theo ngành" has rules per industry, section
# "Cách ghi trong file" how files are written; section numbers differ between releases)
{rulebook}

# README.md of this business (its conventions override the rulebook)
{readme}

# Automatic profile of the raw files (keys, header row, columns, formats, sample rows)
{profile}

# Requirements
- Goal: tables an analyst can query directly. One table per kind of record (e.g. transactions, people, rooms,
  bills, payments, scores, attendance, loans, slips, items); ONE ROW PER REAL RECORD. Stack monthly / per-class /
  per-file sheets of the same kind into one table with a column saying where the row came from (sheet name, class,
  month, account, file) — that information is often needed.
- Keep EVERY informative column (raw names and notes included): add parsed columns next to them instead of
  replacing (e.g. `amount` float from 'Số tiền', `date` datetime64, `note` text). Never invent values.
- Parse every money/number/date cell with the helpers; dates without a year take the year of their sheet / file or
  the README rule; lunar notes -> parse_lunar. Date columns must be datetime64; money float (VND).
- Wide layouts (one column per day / subject / month) -> melt to long rows (person, day/subject, value) when that
  is how questions will ask, keeping the codes as written (e.g. attendance 'P', 'K', 'bỏ').
- "Cách ghi trong file": a blank cell in later rows of a group takes the group's first-row value (forward-fill inside the group only);
  subtotal / total / repeated-header rows are not data (summary_row_mask helps); rows the owner marks as mistakes or
  duplicates in a note ('ghi nhầm', 'trùng', 'ghi lặp', 'bỏ dòng này', 'không tính', 'xem dòng dưới') are dropped and
  their count is written in NOTES; identical rows inside the same order / slip count once, while in a table not kept
  per order two identical rows are two records. A sheet that is an old / partial copy of another ('cũ', '(2)',
  'copy') is used only if it is the complete one — say which you kept.
- Names: keep the name as written AND add `<col>_key = norm_key(...)`. When a directory / list (people, rooms,
  products, partners) exists, map each record to it (by code, phone or name; phones may be written in many ways,
  old 11-digit numbers 01xx map to 03x/05x/07x/08x per the 2018 conversion) and add the directory's id / full name.
- Status words in notes (huỷ, bom, khách không lấy, trả lại, dời, chuyển đi, thôi học ...) -> an explicit status
  column; list the mapping in NOTES.
- Plain, vectorized pandas; the whole load must run in under a minute. No file access, no prints.
Return only the module in one ```python block."""


def free_review_prompt(report):
    return f"""Your module was executed. Report:

{report}

Fix every ERROR and every problem listed (columns that stayed empty or failed to parse, tables with 0 rows,
missing record kinds, wrong row counts, data quirks not yet handled). If everything is right, reply with the single
word KEEP. Otherwise return the complete corrected module in one ```python block."""


FREE_API_DOC = r"""
# Python environment for your answer code (this business is NOT an order/item-line shop)
Already imported: pd, np, re, dt, math and every name below. `B` is the business with B.asof = today (Timestamp).
B.t: dict of the clean tables built for this business (see "Clean tables" below; B.<name> works too).
B.notes: what each table / column means and which data quirks were handled — read it.
B.upto(df, col, x=None)      rows with date column col on or before day x (default today)
B.between(df, col, p)        rows with col in period p, never after today; raises Unanswerable when p lies entirely
                             outside the column's dates (rulebook "Không trả lời được")
B.find(df, col, text)        rows whose column matches text accent/case-insensitively (every word, whole words)
B.require(df, what)          raise Unanswerable("PREMISE: ...") when df is empty
## Periods (inclusive day ranges; Period has .start .end .days)
day(d) days(a,b) month(y,m) month_noyear(m, B.asof) quarter(y,q) quarter_noyear(q, B.asof) year(y)
today(B.asof) yesterday(B.asof) this_month(B.asof) prev_month_same_days(B.asof) last_month(B.asof)
this_week(B.asof) last_week(B.asof) last_n_days(B.asof, n) ytd(B.asof) until(x) prev_period(p) p.shift_years(-1)
tet(Y) before_tet(Y)  weekday_count(p, wd) (0=Mon..6=Sun)
holiday(Y, m, d) (dịp 14/2, 8/3, 20/10, 20/11: 3 days before .. the day)  days_before(p, n) (N ngày trước đó)
rainy_season(Y) (05..11/Y)  dry_season(Y) (12/Y-1 .. 04/Y)  trend_months(Y, m, n=3) (n whole months ending m/Y)
lunar_to_solar(lunar_year, month, day, leap=False); parse_lunar(text, ref=None)
## Parsing and numbers
parse_money (also '3 củ 5 xị', '50 cá', '1tr2'), parse_number, parse_date(x, default_year), parse_time, norm_key,
strip_accents, split_phone, money(x) -> int đồng half-up; round_half_up(x, nd); pct(part, whole) -> 2-dec percent;
pct_change(cur, base)
## Output
Finish with exactly one call: answer(type, value) with type number|percent|string|date|boolean|list|table.
  date -> 'YYYY-MM-DD' or 'YYYY-MM' for month questions; list -> python list (ordered); table -> {"columns":[...],
  "rows":[[...],...]} (first column = object name, then measures in the order asked). Names copied from the data,
  full names as in the shop's list / directory.
If the data cannot answer: raise Unanswerable("reason"); when the question's premise is false, the reason starts
with "PREMISE:" and says what the data shows instead.
"""
