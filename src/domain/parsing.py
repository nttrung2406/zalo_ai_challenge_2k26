"""Robust parsers for messy Vietnamese spreadsheet values (money, numbers, dates, quantities, names)."""
import datetime as dt
import math
import re
import unicodedata

import numpy as np
import pandas as pd

_EXCEL_EPOCH = dt.datetime(1899, 12, 30)


def _isnull(x):
    if x is None:
        return True
    if isinstance(x, float) and math.isnan(x):
        return True
    if x is pd.NaT:
        return True
    if isinstance(x, str) and x.strip().lower() in ("", "nan", "none", "null", "nat", "-", "—"):
        return True
    return False


def _plain_number(s):
    """'92,286.0000' -> 92286.0 ; '305.000' -> 305000 ; '1,5' -> 1.5 ; '22,000' -> 22000."""
    s = s.strip().replace(" ", "").replace(" ", "")
    if not s:
        return None
    neg = s.startswith("-") or (s.startswith("(") and s.endswith(")"))
    s = s.strip("-+()")
    if not re.fullmatch(r"[\d.,]+", s):
        return None
    has_dot, has_comma = "." in s, "," in s
    if has_dot and has_comma:
        # the last separator is the decimal one
        if s.rfind(".") > s.rfind(","):
            s = s.replace(",", "")
        else:
            s = s.replace(".", "").replace(",", ".")
    elif has_dot or has_comma:
        sep = "." if has_dot else ","
        parts = s.split(sep)
        if len(parts) > 2 or (len(parts) == 2 and len(parts[1]) == 3 and parts[0] not in ("", "0")):
            s = s.replace(sep, "")  # thousands separators
        else:
            s = s.replace(sep, ".")  # decimal
    try:
        v = float(s)
    except ValueError:
        return None
    return -v if neg else v


_UNIT_MULT = {"k": 1e3, "nghìn": 1e3, "nghin": 1e3, "ngàn": 1e3, "ngan": 1e3, "tr": 1e6, "triệu": 1e6, "trieu": 1e6,
              "m": 1e6, "tỷ": 1e9, "tỉ": 1e9, "ty": 1e9, "ti": 1e9}


# informal money units: củ = 1 triệu, lít / xị = 100 nghìn, cá / cành = 1 nghìn (rulebook §7); 🍠 = củ, 🐟 = cá
_SLANG_MULT = {"củ": 1e6, "cu": 1e6, "tr": 1e6, "triệu": 1e6, "trieu": 1e6, "m": 1e6, "lít": 1e5, "lit": 1e5,
               "xị": 1e5, "xi": 1e5, "cá": 1e3, "ca": 1e3, "cành": 1e3, "canh": 1e3, "k": 1e3, "nghìn": 1e3,
               "ngàn": 1e3, "nghin": 1e3, "ngan": 1e3}
_SLANG_WORD = re.compile(r"củ|lít|xị|cá|cành|🍠|🐟")
_SLANG_PART = re.compile(r"(\d+(?:[.,]\d+)?)\s*(củ|cu|triệu|trieu|tr|m|lít|lit|xị|xi|cành|canh|cá|ca|nghìn|nghin|ngàn|ngan|k)"
                         r"(?![a-zà-ỹđ])")


def _slang_money(s):
    """'3 củ 5 xị' -> 3_500_000; '3 củ rưỡi' -> 3_500_000; '6 lít 5' -> 650_000; '2 củ 250' -> 2_250_000;
    '1m077' -> 1_077_000; '50 cá' -> 50_000. None when the text is not of this form."""
    s = s.replace("🍠", " củ ").replace("🐟", " cá ").strip()
    total, pos, last = 0.0, 0, None
    for m in _SLANG_PART.finditer(s):
        if s[pos:m.start()].strip():
            return None
        total += float(m.group(1).replace(",", ".")) * _SLANG_MULT[m.group(2)]
        last, pos = _SLANG_MULT[m.group(2)], m.end()
    if last is None:
        return None
    rest = s[pos:].strip()
    if rest in ("rưỡi", "ruoi", "rưởi"):
        total += last / 2
    elif re.fullmatch(r"\d+", rest):
        total += int(rest) * last / 10 ** len(rest)
    elif rest:
        return None
    return total


def parse_money(x):
    """Parse a VND amount written in any common way. Returns float or NaN.

    '305.000đ' '1,01tr' '19tr990' '20,1tr' '120k' '14036k' '92,286.0000' '-10.000đ' '2 triệu' '1tr2' '1.5tr'
    """
    if _isnull(x):
        return np.nan
    if isinstance(x, (bool, np.bool_)):
        return float(x)
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x)
    s = unicodedata.normalize("NFC", str(x)).strip().lower()
    s = re.sub(r"(vnđ|vnd|đồng|dong|đ|d)\.?$", "", s).strip()
    s = s.replace(" ", " ")
    neg = s.startswith("-") or (s.startswith("(") and s.endswith(")"))
    s = s.strip("-+() ")
    if _SLANG_WORD.search(s) or re.fullmatch(r"\d+m\d+", s):
        v = _slang_money(s)
        if v is not None:
            return -v if neg else v
    # '19tr990', '1tr2', '2tr5' : <int><unit><digits>
    m = re.fullmatch(r"(\d+)\s*(tr|triệu|trieu|tỷ|tỉ|ty|k)\s*(\d+)", s)
    if m:
        base = _UNIT_MULT[m.group(2)]
        frac = m.group(3)
        v = int(m.group(1)) * base + int(frac) * base / (10 ** len(frac))
        return -v if neg else v
    m = re.fullmatch(r"([\d.,\s]+?)\s*(k|nghìn|nghin|ngàn|ngan|tr|triệu|trieu|m|tỷ|tỉ|ty|ti)", s)
    if m:
        num = m.group(1).replace(" ", "")
        # with a unit suffix, both '.' and ',' are decimal unless clearly thousands
        if re.fullmatch(r"\d{1,3}([.,]\d{3})+", num) and m.group(2) in ("k", "nghìn", "nghin", "ngàn", "ngan"):
            v = _plain_number(num)
        else:
            v = float(num.replace(",", ".")) if num.count(",") + num.count(".") <= 1 else _plain_number(num)
        if v is None:
            return np.nan
        v *= _UNIT_MULT[m.group(2)]
        return -v if neg else v
    v = _plain_number(s)
    if v is None:
        return np.nan
    return -v if neg else v


def parse_number(x):
    """Parse a plain number (quantity, percent...) possibly written with VN separators or a trailing unit word.
    '1 cây' -> 1 ; '2,5' -> 2.5 ; '1,000' -> 1000 ; '12%' -> 12."""
    if _isnull(x):
        return np.nan
    if isinstance(x, (bool, np.bool_)):
        return float(x)
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x)
    s = unicodedata.normalize("NFC", str(x)).strip()
    m = re.match(r"^\s*([-+]?[\d.,]+)", s)
    if not m:
        return np.nan
    v = _plain_number(m.group(1))
    return np.nan if v is None else v


def split_qty_unit(x):
    """'5 chai' -> (5.0, 'chai'); '1' -> (1.0, None); 3 -> (3.0, None)."""
    if _isnull(x):
        return (np.nan, None)
    if isinstance(x, (int, float, np.integer, np.floating)):
        return (float(x), None)
    s = unicodedata.normalize("NFC", str(x)).strip()
    m = re.match(r"^\s*([-+]?[\d.,]+)\s*(.*)$", s)
    if not m:
        return (np.nan, s or None)
    v = _plain_number(m.group(1))
    unit = m.group(2).strip() or None
    return (np.nan if v is None else v, unit)


_VN_MONTH = r"(?:thg|tháng|th|thang)"


def parse_date(x, default_year=None, dayfirst=True):
    """Parse one date-ish value to pandas Timestamp (normalized to midnight unless time present). NaT on failure.

    Handles: datetime/Timestamp, Excel serial (number or numeric string), 'dd/mm/yyyy[ hh:mm[:ss]]', 'yyyy-mm-dd...',
    'd thg m yyyy', 'd tháng m, yyyy', 'dd/mm' (uses default_year), 'dd-mm-yyyy', 'dd.mm.yyyy', 'dd/mm/yy'.
    """
    if _isnull(x):
        return pd.NaT
    if isinstance(x, pd.Timestamp):
        return x
    if isinstance(x, (dt.datetime, dt.date)):
        return pd.Timestamp(x)
    if isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool):
        if 20000 < float(x) < 80000:
            return pd.Timestamp(_EXCEL_EPOCH + dt.timedelta(days=float(x))).round("s")
        return pd.NaT
    s = unicodedata.normalize("NFC", str(x)).strip().lower()
    s = _WEEKDAY_PREFIX.sub("", s)  # 'Thứ ba, 01/07/2025', 'T6 02/01', 'CN 05/01'
    m = re.fullmatch(r"t(\d{1,2})/(\d{1,2})", s)  # 'T1/25' = ngày 25 tháng 1 (year from the sheet)
    if m and default_year and int(m.group(1)) <= 12:
        return _mk(int(default_year), int(m.group(1)), int(m.group(2)))
    if re.fullmatch(r"\d{5}(\.\d+)?", s):
        return parse_date(float(s))
    m = re.fullmatch(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?:[ t](\d{1,2}):(\d{2})(?::(\d{2}))?(?:\.\d+)?)?", s)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        return _mk(y, mo, d, m.group(4), m.group(5), m.group(6))
    m = re.fullmatch(r"(\d{1,2})[/.-](\d{1,2})[/.-](\d{2,4})(?:,?\s+(\d{1,2})[:h](\d{2})(?::(\d{2}))?)?", s)
    if m:
        a, b, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if y < 100:
            y += 2000
        d, mo = (a, b) if dayfirst else (b, a)
        if mo > 12 and d <= 12:
            d, mo = mo, d
        return _mk(y, mo, d, m.group(4), m.group(5), m.group(6))
    m = re.fullmatch(r"(?:ngày\s*)?(\d{1,2})\s*" + _VN_MONTH + r"\s*(\d{1,2}),?\s*(?:năm\s*)?(\d{4})(?:\s+(\d{1,2}):(\d{2})(?::(\d{2}))?)?", s)
    if m:
        return _mk(int(m.group(3)), int(m.group(2)), int(m.group(1)), m.group(4), m.group(5), m.group(6))
    m = re.fullmatch(r"(\d{1,2})[/.-](\d{1,2})", s)
    if m and default_year:
        d, mo = int(m.group(1)), int(m.group(2))
        return _mk(int(default_year), mo, d)
    m = re.fullmatch(r"(?:ngày\s*)?(\d{1,2})\s*" + _VN_MONTH + r"\s*(\d{1,2})", s)
    if m and default_year:
        return _mk(int(default_year), int(m.group(2)), int(m.group(1)))
    try:
        return pd.to_datetime(s, dayfirst=dayfirst)
    except (ValueError, TypeError, OverflowError):
        return pd.NaT


_WEEKDAY_PREFIX = re.compile(r"^(thứ\s*(hai|ba|tư|năm|sáu|bảy|bẩy|[2-7])|chủ\s*nhật|cn|t[2-7])\s*[,\-–]?\s+(?=\d)")


def _mk(y, mo, d, hh=None, mm=None, ss=None):
    try:
        return pd.Timestamp(y, mo, d, int(hh or 0), int(mm or 0), int(ss or 0))
    except ValueError:
        return pd.NaT


def parse_time(x):
    """Return (hour, minute, second) tuple or None. Accepts '06:00:25', datetime, Excel fraction, '6h30'."""
    if _isnull(x):
        return None
    if isinstance(x, (pd.Timestamp, dt.datetime)):
        return (x.hour, x.minute, x.second)
    if isinstance(x, dt.time):
        return (x.hour, x.minute, x.second)
    if isinstance(x, (float, np.floating)) and 0 <= x < 1:
        secs = round(x * 86400)
        return (secs // 3600, secs % 3600 // 60, secs % 60)
    s = str(x).strip().lower()
    m = re.search(r"(\d{1,2})[:h](\d{2})?(?::(\d{2}))?", s)
    if m:
        return (int(m.group(1)), int(m.group(2) or 0), int(m.group(3) or 0))
    return None


def money_series(s):
    return s.map(parse_money).astype(float)


def number_series(s):
    return s.map(parse_number).astype(float)


def date_series(s, default_year=None):
    return pd.to_datetime(s.map(lambda v: parse_date(v, default_year)), errors="coerce")


# ---------- names ----------

def strip_accents(s):
    s = unicodedata.normalize("NFD", str(s))
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return s.replace("đ", "d").replace("Đ", "D")


def norm_key(s):
    """Spelling-insensitive key: NFC lower, accents removed, punctuation removed, spaces collapsed."""
    if _isnull(s):
        return ""
    s = strip_accents(unicodedata.normalize("NFC", str(s)).lower())
    s = re.sub(r"[^0-9a-z]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


_PHONE = re.compile(r"[\s\-–—:(,]*\(?(?:\+?84|0)(?:[\s.\-]?\d){8,10}\)?\s*$")


def split_phone(name):
    """'Triệu Linh An - 0327 988 481' -> ('Triệu Linh An', '0327988481')."""
    if _isnull(name):
        return (None, None)
    s = unicodedata.normalize("NFC", str(name)).strip()
    m = _PHONE.search(s)
    if not m:
        return (s, None)
    phone = re.sub(r"\D", "", m.group(0))
    if phone.startswith("84"):
        phone = "0" + phone[2:]
    return (s[: m.start()].strip(" -–—:,"), phone)


WALKIN_KEYS = {"khach le", "kl", "le", "khach vang lai", "vang lai", "khach", "k le", "khachle", "kh le", "walk in",
               "walkin", "guest", "khach qua duong"}


def is_walkin(name):
    return _isnull(name) or norm_key(name) in WALKIN_KEYS


_IMEI = re.compile(r"\d{14,17}")


def parse_imeis(x):
    """IMEI cell -> tuple of IMEIs. Dual-SIM phones carry two in one cell ('352349850689238 / 355905236706801');
    numeric cells may come back as floats ('3.5e14' or '352349850689238.0')."""
    if _isnull(x):
        return ()
    if isinstance(x, float) and x.is_integer():
        x = int(x)
    s = str(x).strip()
    if s.endswith(".0"):
        s = s[:-2]
    return tuple(dict.fromkeys(_IMEI.findall(s)))
