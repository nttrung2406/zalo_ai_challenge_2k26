"""Vietnamese naming variants (North/South words, abbreviations) for matching names written in questions to names
written in the data. Generic vocabulary only: never product names of a particular shop.

canon_name(text) -> normalized key (like parsing.norm_key) with every variant rewritten to one canonical spelling,
so 'Lạc rang' and 'Đậu phộng rang' give the same key.
"""
import difflib
import re
import unicodedata

from .parsing import norm_key

# (accented regex on NFC lower-case text, replacement). Used for words whose accent-free form is ambiguous
# (lợn/lon 'can', rán/ran, lạc/lac, tất/tắt, kệ/kê).
_ACCENTED = [
    (r"\blợn\b", "heo"),
    (r"\brán\b", "chiên"),
    (r"\blạc\b", "đậu phộng"),
    (r"\btất chân\b", "bao chân"),
    (r"\btất\b(?!\s+cả)", "bao chân"),
    (r"\bvớ\b", "bao chân"),
    (r"\bkệ\b", "giá đỡ"),
    (r"\bbát\b", "chén"),
    (r"\bthìa\b", "muỗng"),
    (r"\bvừng\b", "mè"),
    (r"\bngô\b", "bắp"),
    (r"\bdứa\b", "thơm"),
    (r"\bkhóm\b", "thơm"),
    (r"\bquả\b(?=\s+\w)", "trái"),
    (r"\bmì chính\b", "bột ngọt"),
    (r"\bxì dầu\b", "nước tương"),
    (r"\bmỳ\b", "mì"),
    (r"\bly\b", "cốc"),
    (r"\bcốc\s+sạc\b", "củ sạc"),
    (r"\bdầu\s+(?=(nhớt|láp|máy|hộp số))", "nhớt "),
]

# (regex on accent-free normalized key, replacement): unambiguous variants, also typed without accents.
_PLAIN = [
    (r"\bdau phu\b", "dau hu"),
    (r"\btau hu\b", "dau hu"),
    (r"\bngao\b", "ngheu"),
    (r"\bca trau\b", "ca loc"),
    (r"\bca qua\b", "ca loc"),
    (r"\bgang tay\b", "bao tay"),
    (r"\bhoa qua\b", "trai cay"),
    (r"\bcoc sac\b", "cu sac"),
    (r"\bsac du phong\b", "pin du phong"),
    (r"\btai nghe khong day\b", "tai nghe bluetooth"),
    (r"\bop dien thoai\b", "op lung"),
    (r"\bvo xe\b", "lop xe"),
    (r"\bsam\b", "ruot"),
    (r"\bmieng dan\b", "dan"),
    (r"\bkinh cuong luc\b", "dan cuong luc"),
    (r"\bphanh\b", "thang"),
    (r"\bbugi\b", "bu gi"),
    (r"\bvs\b", "ve sinh"),
    (r"\bbd\b", "bao duong"),
    (r"\byaourt\b", "sua chua"),
    (r"\byogurt\b", "sua chua"),
]
_ACC_RE = [(re.compile(a), b) for a, b in _ACCENTED]
_PLAIN_RE = [(re.compile(a), b) for a, b in _PLAIN]


def canon_name(text):
    if text is None:
        return ""
    s = unicodedata.normalize("NFC", str(text)).lower()
    for rx, rep in _ACC_RE:
        s = rx.sub(rep, s)
    k = norm_key(s)
    for rx, rep in _PLAIN_RE:
        k = rx.sub(rep, k)
    return re.sub(r"\s+", " ", k).strip()


def _tokens(k):
    return [t for t in k.split() if t]


def _tok_match(a, b):
    if a == b:
        return 1.0
    if any(c.isdigit() for c in a) or any(c.isdigit() for c in b):
        # '330ml' vs '330': digits must agree
        da, db = re.sub(r"\D", "", a), re.sub(r"\D", "", b)
        return 0.8 if da and da == db and (a.startswith(b) or b.startswith(a)) else 0.0
    if len(a) >= 4 and len(b) >= 4:
        r = difflib.SequenceMatcher(None, a, b).ratio()
        return r if r >= 0.8 else 0.0
    return 0.0


def match_score(q, n):
    """Similarity in [~-1, 1.1] between a canonical query key q and a canonical candidate key n: character ratio +
    query-token coverage + candidate-token precision, minus a penalty per number of the query missing in n."""
    if not q or not n:
        return 0.0
    if q == n:
        return 2.0
    qt, nt = _tokens(q), _tokens(n)
    cov = sum(max((_tok_match(a, b) for b in nt), default=0.0) for a in qt) / len(qt)
    prec = sum(max((_tok_match(b, a) for a in qt), default=0.0) for b in nt) / len(nt)
    ratio = difflib.SequenceMatcher(None, q, n).ratio()
    nums_q = {re.sub(r"\D", "", t) for t in qt if any(c.isdigit() for c in t)}
    nums_n = {re.sub(r"\D", "", t) for t in nt if any(c.isdigit() for c in t)}
    miss = len(nums_q - nums_n)
    s = 0.3 * ratio + 0.45 * cov + 0.25 * prec - 0.3 * miss
    if re.search(r"(^| )" + re.escape(q) + r"( |$)", n) or re.search(r"(^| )" + re.escape(n) + r"( |$)", q):
        s += 0.1
    return s
