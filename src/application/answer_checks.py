"""Deterministic sanity checks on one executed answer (no LLM): flags that tell the reviewer what looks wrong.

Each flag is (severity, message). Severity 3 = almost surely wrong, 2 = suspicious, 1 = worth a second look.
"""
import math
import re
import unicodedata

from ..domain.parsing import norm_key

# rulebook-undefined judgement words (only flagged when the split's rulebook does not mention them)
UNDEFINED_TERMS = ["thân thiện", "khó tính", "uy tín", "đáng tin cậy", "trung thực", "ngon nhất", "chất lượng",
                   "lành nghề", "dễ thương", "nhiệt tình", "tận tâm", "vui vẻ"]
# information shops practically never record
UNRECORDED_INFO = ["giới tính", "địa chỉ", "lý do", "vì sao", "tại sao", "nguyên nhân", "tuổi khách", "quê",
                   "nghề nghiệp", "thời tiết", "đánh giá", "hài lòng"]
LOOKUP_FAILURE = ["không tìm thấy", "mẫu số bằng 0", "kỳ so sánh bằng 0", "không có dòng bán", "không có đơn",
                  "khong tim thay", "not found", "keyerror", "indexerror", "no match", "empty"]

_COUNT_CUES = re.compile(r"\b(bao nhieu|may|so) (don|khach|lan|luot|phieu|xe|ngay|mat hang|san pham|mon|lo|dot|"
                         r"nhan vien|tho|chiec|may|cai|hop|chai|goi|thung|ly|ve)\b")
_PROFIT_CUES = re.compile(r"\b(lai|loi|loi nhuan)\b")
_CHANGE_CUES = re.compile(r"\b(chenh|hon|kem|tang|giam|lech|so voi|thay doi)\b")
_DIFF_CUES = re.compile(r"\b(chenh|hon|kem|tang|giam|lech|lai|loi|lo|so voi|thay doi)\b")


def _k(s):
    return " " + norm_key(s) + " "


def _has(text_k, words):
    return any(_k(w) in text_k for w in words)


_HOW_MUCH = r"(bao nhiêu|bao nhieu|bnhiu|bnh|bn|mấy|nhiêu)"


def expected_shape(question):
    """What the wording asks for: dict with optional keys type, k (list length), month (bool), list (bool)."""
    q = _k(question)
    raw = unicodedata.normalize("NFC", str(question)).lower()
    exp = {}
    if " thang nao " in q or " thang mo " in q:
        exp.update(type="date", month=True)
    elif re.search(r" (ngay|bua|hom) ?(nao|naof|mo|may) ", q) and " may ngay " not in q:
        exp.update(type="date")
    elif "%" in raw or " phan tram " in q or " ti le " in q or " ty le " in q:
        exp["type"] = "percent"
    if re.search(r" (lan luot|lan nuot|moi loai|tung loai|tung nhom|moi nhom|tung thang|moi thang|moi kenh|"
                 r"tung kenh|tung ben|moi ben) ", q) or len(re.findall(r"\b" + _HOW_MUCH + r"\b", raw)) >= 2:
        exp["list"] = True
    if re.search(r"(mỗi|từng|từg) (người|ngừi|nhân viên|thợ|nhà cung cấp)\b", raw) or re.search(
            r"\bbảng\b", raw) or re.search(r"\bkèm (theo )?(số|tiền)", raw):
        exp["type"] = "table"
        exp.pop("list", None)
    m = re.search(r" top (\d{1,2}) ", q)
    for mm in ([] if m else re.finditer(r" (\d{1,2}) (mat hang|san pham|mon|khach hang|khach|nhan vien|tho|"
                                        r"nha cung cap|thuoc|loai|hang|dong may)(?= )", q)):
        before = q[:mm.start()].split()
        if not (before and re.fullmatch(r"\d{1,2}", before[-1])):  # '8/25 thợ' is a date, not 'top 25'
            m = mm
            break
    if m and exp.get("type") not in ("table", "date") and re.search(r" (nao|top|nhat|nhieu nhat|cao nhat) ", q):
        exp.update(type="list", k=int(m.group(1)))
    elif m and exp.get("type") == "table":
        exp["k"] = int(m.group(1))
    elif " liet ke " in q or " ke giup " in q or (" nhung " in q and " nao " in q and "type" not in exp):
        exp.setdefault("type", "list")
    if "type" not in exp and not exp.get("list") and " nhat " in q and re.search(
            r" (nao|ai|gi|mo|chi) ", q) and not re.search(r" (bao nhieu|bnhiu|may) ", q):
        exp["type"] = "string"  # 'mặt hàng nào bán chạy nhất' -> one name
    if "type" not in exp and not exp.get("list") and re.search(
            r" (co|da|con|phai|dung|deu|lien tuc) .*(khong|ko|hok|hong|khoong|chua|ha|ta) $", q) \
            and not re.search(r" (bao nhieu|bnhiu|may|nao|mo|nhieu|hay|ai) ", q):
        exp["type"] = "boolean"
    return exp


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def sanity_flags(question, res, rulebook="", scale=None):
    """Flags for one sandbox result {"result": record} | {"error": msg}. `scale` ~ all-time revenue of the shop."""
    flags = []
    if "error" in res:
        last = [ln for ln in str(res["error"]).strip().splitlines() if ln.strip()]
        return [(3, "ERROR: " + (str(res["error"]).splitlines()[0][:300] if last else "unknown"))]
    rec = res.get("result") or {}
    t, v = rec.get("type"), rec.get("answer")
    qk, rbk = _k(question), _k(rulebook)
    undefined = [w for w in UNDEFINED_TERMS if _k(w) in qk and _k(w) not in rbk]
    unrecorded = [w for w in UNRECORDED_INFO if _k(w) in qk]
    if t == "unanswerable":
        reason = str(rec.get("reason") or "")
        if undefined or unrecorded:
            return flags
        if not reason.strip():
            flags.append((2, "Unanswerable with empty reason: was it a crash/lookup failure rather than missing data?"))
        elif reason.strip().upper().startswith("PREMISE"):
            flags.append((1, f"false premise ({reason[:160]}): confirm with an accent-insensitive search (nicknames, "
                             "abbreviations, phone formats, nearby dates) that the fact really is absent or different"))
        elif _has(_k(reason), LOOKUP_FAILURE):
            flags.append((3, f"Unanswerable came from a LOOKUP FAILURE ({reason[:120]}): a failed lookup is not "
                             "'data lacks the info'. Fix the name matching / filters, or read RAW, or abstain."))
        else:
            flags.append((1, f"Unanswerable ({reason[:120]}): confirm the raw files (RAW/README) really lack it."))
        return flags
    if t == "abstain":
        return flags
    if undefined:
        flags.append((3, f"question uses {undefined} which the rulebook does not define -> should be unanswerable"))
    if unrecorded:
        flags.append((2, f"question asks about {unrecorded}: shops rarely record this; unanswerable unless a column "
                         "really holds it"))
    exp = expected_shape(question)
    et = exp.get("type")
    if et == "percent" and t not in ("percent", "list", "table"):
        flags.append((2, f"question asks for a percentage but type is {t}"))
    if et == "date":
        if t != "date":
            flags.append((3, f"question asks which {'month' if exp.get('month') else 'day'} but type is {t}"))
        elif exp.get("month") and not re.fullmatch(r"\d{4}-\d{2}", str(v)):
            flags.append((3, "month question: answer must be 'YYYY-MM'"))
        elif not exp.get("month") and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(v)):
            flags.append((3, "day question: answer must be 'YYYY-MM-DD'"))
    if et == "table" and t != "table":
        flags.append((2, f"question asks a value per object (mỗi người/khách ... bao nhiêu) -> table, got {t}"))
    if et == "list" and t not in ("list", "table"):
        flags.append((2, f"question asks for a list (top k / liệt kê) but type is {t}"))
    if exp.get("list") and t not in ("list", "table"):
        flags.append((2, f"question asks several values in order (lần lượt / mỗi loại) -> list, got {t}"))
    if et == "string" and t not in ("string", "unanswerable"):
        flags.append((2, f"question asks for ONE object (… nào … nhất) -> string, got {t}"))
    if et == "boolean" and t != "boolean":
        flags.append((1, f"yes/no question (có ... không) but type is {t}"))
    names = [v] if t == "string" else (v if t == "list" else [])
    if any(isinstance(x, str) and re.match(r"^[CN]:", x) for x in names):
        flags.append((3, "answer contains an internal key ('C:...'/'N:...'): convert with B.customer_name / "
                         "B.product_name"))
    if t == "list":
        if not v:
            flags.append((3, "empty list: wrong filter, wrong period or failed name matching?"))
        elif exp.get("k") and len(v) > exp["k"]:
            flags.append((3, f"list has {len(v)} items, question asks for {exp['k']}"))
        elif exp.get("k") and len(v) < exp["k"]:
            flags.append((1, f"list has {len(v)} items < {exp['k']} asked: OK only if fewer candidates exist"))
    if t == "table" and not (isinstance(v, dict) and v.get("rows")):
        flags.append((3, "empty table"))
    elif t == "table" and exp.get("k") and len(v["rows"]) > exp["k"]:
        flags.append((3, f"table has {len(v['rows'])} rows, question asks for {exp['k']}"))
    if t in ("number", "percent") and _num(v):
        if isinstance(v, float) and math.isnan(v):
            flags.append((3, "NaN"))
        elif v == 0:
            flags.append((2, "result is 0: is that plausible? 0 often means a failed filter/lookup or a period "
                             "with no data (then it is unanswerable, not 0)"))
        if t == "percent" and abs(v) > 500:
            flags.append((2, f"percent {v} is implausibly large (|x| > 500)"))
        if t == "percent" and 0 < abs(v) < 1 and "%" not in str(question):
            flags.append((1, "percent below 1: did you return a fraction instead of a percentage?"))
        if v < 0 and not _DIFF_CUES.search(qk):
            flags.append((3 if _COUNT_CUES.search(qk) else 2, "negative value for a quantity that cannot be negative"))
        elif v < 0 and _PROFIT_CUES.search(qk) and not _CHANGE_CUES.search(qk):
            flags.append((2, "negative profit: check cost (cost per SOLD unit x qty, not x qty_base), revenue rule "
                             "and period"))
        if t == "number" and scale and abs(v) > 1.5 * scale:
            flags.append((2, f"{v:,.0f} exceeds the shop's ALL-TIME revenue ({scale:,.0f}): implausible"))
    return flags


def severity(flags):
    return sum(s for s, _ in flags)


def coerce_record(question, rec):
    """Fix format slips that have exactly one reading: e.g. a month question answered 'tháng 7/2025' -> '2025-07'."""
    if not rec:
        return rec
    exp = expected_shape(question)
    if exp.get("type") == "string" and rec.get("type") == "list" and len(rec.get("answer") or []) == 1 \
            and isinstance(rec["answer"][0], str):
        return {**rec, "type": "string", "answer": rec["answer"][0]}
    if rec.get("type") not in ("string", "date"):
        return rec
    if not exp.get("month"):
        return rec
    s = str(rec.get("answer", "")).strip()
    m = re.fullmatch(r"(\d{4})-(\d{1,2})(?:-\d{1,2})?", s)
    if m:
        y, mo = int(m.group(1)), int(m.group(2))
    else:
        found = re.findall(r"(\d{1,2})\s*[/\-.]\s*(\d{4}|\d{2})\b", s)
        if len(found) != 1:
            return rec
        mo, y = int(found[0][0]), int(found[0][1])
        y = y + 2000 if y < 100 else y
    if not 1 <= mo <= 12:
        return rec
    return {**rec, "type": "date", "answer": f"{y:04d}-{mo:02d}"}
