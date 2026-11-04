"""Inclusive day-range periods and the rulebook's time expressions (§2)."""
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
