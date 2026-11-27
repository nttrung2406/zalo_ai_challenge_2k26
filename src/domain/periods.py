"""Inclusive day-range periods and the rulebook's time expressions (§2)."""
import re

import pandas as pd

from .errors import Unanswerable


class Period:
    def __init__(self, start, end, label=""):
        self.start = pd.Timestamp(start).normalize()
        self.end = pd.Timestamp(end).normalize()
        self.label = label

    @property
    def days(self):
        return (self.end - self.start).days + 1

    def contains(self, ts):
        d = pd.to_datetime(ts).dt.normalize() if isinstance(ts, pd.Series) else pd.Timestamp(ts).normalize()
        return (d >= self.start) & (d <= self.end)

    def shift_years(self, n):
        return Period(_add_years(self.start, n), _add_years(self.end, n), f"{self.label} {n:+d}y")

    def __repr__(self):
        return f"Period({self.start.date()}..{self.end.date()} {self.label})"


def _add_years(ts, n):
    try:
        return ts.replace(year=ts.year + n)
    except ValueError:  # 29/2
        return ts.replace(year=ts.year + n, day=28)


def _d(x):
    if isinstance(x, Period):  # a period passed where a date is expected: use its last day
        x = x.end
    return pd.Timestamp(x).normalize()


def day(d):
    return Period(d, d, f"ngày {_d(d).date()}")


def days(a, b):
    """'từ a đến b' inclusive."""
    return Period(a, b, f"{_d(a).date()}..{_d(b).date()}")


def month(y, m):
    s = pd.Timestamp(int(y), int(m), 1)
    return Period(s, s + pd.offsets.MonthEnd(0), f"tháng {m}/{y}")


def month_noyear(m, asof):
    """'tháng M' without a year: this year unless that month is after today, else last year."""
    asof = _d(asof)
    y = asof.year if pd.Timestamp(asof.year, int(m), 1) <= asof else asof.year - 1
    return month(y, m)


def quarter(y, q):
    s = pd.Timestamp(int(y), 3 * (int(q) - 1) + 1, 1)
    return Period(s, s + pd.offsets.QuarterEnd(0), f"quý {q}/{y}")


def quarter_noyear(q, asof):
    asof = _d(asof)
    y = asof.year if pd.Timestamp(asof.year, 3 * (int(q) - 1) + 1, 1) <= asof else asof.year - 1
    return quarter(y, q)


def year(y):
    return Period(pd.Timestamp(int(y), 1, 1), pd.Timestamp(int(y), 12, 31), f"năm {y}")


def today(asof):
    return day(asof)


def yesterday(asof):
    return day(_d(asof) - pd.Timedelta(days=1))


def this_month(asof):
    a = _d(asof)
    return Period(a.replace(day=1), a, "tháng này")


def prev_month_same_days(asof):
    """Compare-to period for 'tháng này': day 1..same day number of last month (capped at month end)."""
    a = _d(asof)
    first_prev = (a.replace(day=1) - pd.Timedelta(days=1)).replace(day=1)
    last_prev = a.replace(day=1) - pd.Timedelta(days=1)
    end = min(first_prev.replace(day=min(a.day, last_prev.day)), last_prev)
    return Period(first_prev, end, "cùng kỳ tháng trước")


def last_month(asof):
    a = _d(asof)
    lp = a.replace(day=1) - pd.Timedelta(days=1)
    return month(lp.year, lp.month)


def this_week(asof):
    a = _d(asof)
    return Period(a - pd.Timedelta(days=a.weekday()), a, "tuần này")


def last_week(asof):
    a = _d(asof)
    mon = a - pd.Timedelta(days=a.weekday() + 7)
    return Period(mon, mon + pd.Timedelta(days=6), "tuần trước")


def last_n_days(asof, n):
    a = _d(asof)
    return Period(a - pd.Timedelta(days=int(n) - 1), a, f"{n} ngày gần nhất")


def ytd(asof):
    a = _d(asof)
    return Period(pd.Timestamp(a.year, 1, 1), a, "từ đầu năm")


def until(asof_or_date):
    """'đến hết ngày X' for stock/debt style questions: from the beginning of data to X."""
    return Period(pd.Timestamp(2000, 1, 1), asof_or_date, f"đến hết {_d(asof_or_date).date()}")


# Lunar calendar: the data is injected by the application (see set_calendar); the domain never reads files.
_CAL = None


def set_calendar(df):
    """Install the solar-lunar calendar (DataFrame with date, lunar_day, lunar_month, lunar_year, lunar_leap)."""
    global _CAL
    _CAL = df


def calendar():
    if _CAL is None:
        raise RuntimeError("lunar calendar not set; call set_calendar() first")
    return _CAL


def lunar_to_solar(lyear, lmonth, lday, leap=False):
    c = calendar()
    r = c[(c.lunar_year == lyear) & (c.lunar_month == lmonth) & (c.lunar_day == lday)
          & (c.lunar_leap.astype(str).str.lower() == str(leap).lower())]
    if r.empty:
        raise Unanswerable(f"lịch không có ngày âm {lday}/{lmonth}/{lyear}")
    return r.date.iloc[0]


def tet(y):
    """Tết năm Y: 23 tháng Chạp (lunar year Y-1) .. mùng 10 tháng Giêng (lunar year Y)."""
    return Period(lunar_to_solar(y - 1, 12, 23), lunar_to_solar(y, 1, 10), f"Tết {y}")


def before_tet(y):
    """Same number of days immediately before 23 tháng Chạp."""
    t = tet(y)
    return Period(t.start - pd.Timedelta(days=t.days), t.start - pd.Timedelta(days=1), f"trước Tết {y}")


def holiday(y, m, d, before=3):
    """Dịp lễ 14/2, 8/3, 20/10, 20/11 năm Y: from `before` days before the holiday to the end of the holiday
    (dịp 8/3/2026 = 05/03/2026..08/03/2026, 4 days)."""
    h = pd.Timestamp(int(y), int(m), int(d))
    return Period(h - pd.Timedelta(days=before), h, f"dịp {d}/{m}/{y}")


def days_before(p, n):
    """'N ngày trước đó' of a period / occasion: the n days immediately before p.start."""
    return Period(p.start - pd.Timedelta(days=int(n)), p.start - pd.Timedelta(days=1), f"{n} ngày trước {p.label}")


def rainy_season(y):
    """Mùa mưa năm Y: 1 May .. 30 Nov of year Y."""
    return Period(pd.Timestamp(int(y), 5, 1), pd.Timestamp(int(y), 11, 30), f"mùa mưa {y}")


def dry_season(end_year):
    """Mùa khô ending in April of `end_year`: 1 Dec (end_year - 1) .. 30 Apr end_year."""
    return Period(pd.Timestamp(int(end_year) - 1, 12, 1), pd.Timestamp(int(end_year), 4, 30),
                  f"mùa khô {int(end_year) - 1}-{end_year}")


def trend_months(y, m, n=3):
    """'3 tháng (xu hướng)': the n whole consecutive months ending with month m/y, oldest first."""
    end = pd.Timestamp(int(y), int(m), 1)
    return [month((end - pd.DateOffset(months=k)).year, (end - pd.DateOffset(months=k)).month)
            for k in range(n - 1, -1, -1)]


def prev_period(p):
    """Immediately preceding period of the same length (for 'so với kỳ trước')."""
    if p.start.day == 1 and (p.end + pd.Timedelta(days=1)).day == 1:  # whole months
        n_months = (p.end.year - p.start.year) * 12 + p.end.month - p.start.month + 1
        s = p.start - pd.DateOffset(months=n_months)
        return Period(s, p.start - pd.Timedelta(days=1), "kỳ trước")
    return Period(p.start - pd.Timedelta(days=p.days), p.start - pd.Timedelta(days=1), "kỳ trước")


def weekday_count(p, wd):
    """Number of days with weekday wd (0=Mon..6=Sun) in period."""
    r = pd.date_range(p.start, p.end)
    return int((r.weekday == wd).sum())


_LUNAR_MONTH_WORD = {"giêng": 1, "gieng": 1, "chạp": 12, "chap": 12}
_LUNAR_DAY_MONTH = re.compile(r"(?:(rằm|ram)|(?:mùng|mồng|mung|mong)?\s*(\d{1,2}))\s*(?:/|-|\s+tháng\s+|\s+thang\s+)"
                              r"(\d{1,2}|giêng|gieng|chạp|chap)(?:\s*(?:/|năm)\s*(\d{4}))?")
_LUNAR_MARK = re.compile(r"âm|ÂL|\bal\b|\bam\b|âl|rằm|ram\b|mùng|mồng|giêng|chạp", re.I)


def parse_lunar(text, ref=None, year=None):
    """Lunar date written in a note -> solar Timestamp (rulebook §7, calendar.csv), NaT when none is found.

    Handles 'rằm tháng Giêng', 'rằm tháng 9', 'mùng 5/4 âm', '17/8 ÂL', '6/7 âm', 'mùng 2 tháng Chạp', '15/1/2026 âm'.
    The lunar year: `year` if given, else the first solar date on or after `ref` (e.g. the order date), else the
    nearest to today's calendar range."""
    if text is None or (isinstance(text, float) and text != text):
        return pd.NaT
    s = str(text).strip().lower()
    if not _LUNAR_MARK.search(s):
        return pd.NaT
    m = _LUNAR_DAY_MONTH.search(s)
    if not m:
        return pd.NaT
    day = 15 if m.group(1) else int(m.group(2))
    mo = m.group(3)
    month = _LUNAR_MONTH_WORD.get(mo) or int(mo)
    years = [int(m.group(4))] if m.group(4) else ([year] if year else None)
    if years is None:
        base = calendar()
        ref_ts = pd.Timestamp(ref) if ref is not None else None
        if ref_ts is not None:
            row = base[base.date == ref_ts.normalize()]
            ly = int(row.lunar_year.iloc[0]) if len(row) else ref_ts.year
        else:
            ly = int(base.lunar_year.median())
        years = [ly - 1, ly, ly + 1]
    out = []
    for y in years:
        for leap in (False, True):
            try:
                out.append(pd.Timestamp(lunar_to_solar(y, month, day, leap)))
            except Exception:  # noqa: BLE001
                pass
    if not out:
        return pd.NaT
    out.sort()
    if ref is not None and not m.group(4) and not year:
        later = [d for d in out if d >= pd.Timestamp(ref).normalize()]
        return later[0] if later else out[-1]
    return out[0]
