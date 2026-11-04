"""Dev-only: LLM-free check of loaders + rules library on common train templates.

python -m src devcheck biz_111 [biz_115 ...]   (needs the loader to exist)
"""
import json
import os
import re
from collections import Counter

from ..adapters.storage.split_dir import DirectorySplit
from ..config import ROOT
from ..domain import rules as dm
from ..domain.parsing import norm_key
from ..domain.scoring import score_one
from .container import Container
M = r"(?:thang|th)\s*(\d{1,2})\s*(?:nam\s*)?(\d{4})"


def _period(q, asof):
    k = norm_key(q)
    m = re.search(M, k)
    if m:
        return dm.month(int(m.group(2)), int(m.group(1)))
    if "hom qua" in k or "hqua" in k or "bua qua" in k:
        return dm.yesterday(asof)
    if "hom nay" in k or "hnay" in k:
        return dm.today(asof)
    if "tuan truoc" in k or "tuan roi" in k:
        return dm.last_week(asof)
    if "tuan nay" in k:
        return dm.this_week(asof)
    if "thang nay" in k:
        return dm.this_month(asof)
    m = re.search(r"(\d+) ngay gan nhat", k)
    if m:
        return dm.last_n_days(asof, int(m.group(1)))
    return None


def classify(q):
    k = norm_key(q)
    if re.search(r"tang hay giam|thay doi|so voi|so vs|hon hay kem|cung ky|ti trong|chiem|nhom|ca chieu|ca sang|"
                 r"nhan vien|kenh|tien mat|chuyen khoan|cod|no\b|nhap|ton|gia|ngay nao|lai|khach mua (it nhat|tu)|"
                 r"mat hang|don hang co|tro len|size|ly|kg|cay|thung", k):
        if re.search(r"(top|\d) .*(ban chay|ban nhieu|hot)|(ban chay|hot) nhat", k) and "nhom" not in k:
            return "top_products"
        return None
    if re.search(r"(huy|hủy)", k) and re.search(r"ti le|%|phan tram", k):
        return "cancel_rate"
    if re.search(r"huy", k) and re.search(r"may don|bao nhieu don|bn don|bnhiu don|so don", k):
        return "cancelled"
    if re.search(r"trung binh|binh quan|gia tri .*mot don", k):
        return "aov"
    if re.search(r"(top|\d) .*(ban chay|ban nhieu|hot)|(ban chay|hot|ban nhieu) nhat", k):
        return "top_products"
    if re.search(r"khach .*(nhieu tien|chi tieu|tien mua)", k):
        return "top_customers"
    if re.search(r"may don|bao nhieu don|bn don|bnhiu don|so don|bill|bnhiu dh|bn dh|so dh|tong .*don", k):
        return "orders"
    if re.search(r"dthu|doanh thu|ban (duoc|dc|đc) .*tien|ban duoc tong cong bao nhieu tien|thu ve", k):
        return "revenue"
    return None


def solve(B, q):
    kind = classify(q["question"])
    p = _period(q["question"], B.asof)
    if not kind or p is None:
        return None, kind
    k = norm_key(q["question"])
    try:
        if kind == "revenue":
            return dm.answer("number", dm.revenue(B, p)), kind
        if kind == "orders":
            return dm.answer("number", dm.order_count(B, p)), kind
        if kind == "aov":
            return dm.answer("number", dm.avg_order_value(B, p)), kind
        if kind == "cancelled":
            return dm.answer("number", dm.cancelled_count(B, p)), kind
        if kind == "cancel_rate":
            return dm.answer("percent", dm.cancel_rate(B, p)), kind
        m = re.search(r"top (\d+)|(\d+) (?:mat hang|san pham|sp|mon|hang|khach)", k)
        n = int(m.group(1) or m.group(2)) if m else None
        if kind == "top_products":
            r = dm.top_products(B, p, n or 1)
            return (dm.answer("list", r) if n else dm.answer("string", r[0])), kind
        if kind == "top_customers":
            r = dm.top_customers(B, p, n or 1)
            return (dm.answer("list", r) if n else dm.answer("string", r[0])), kind
    except dm.Unanswerable as e:
        return {"type": "unanswerable", "reason": str(e)}, kind
    return None, kind


def check(biz_id, split="train", verbose=True):
    sp = DirectorySplit(os.path.join(ROOT, split))
    dm.set_calendar(sp.calendar())
    qs = [q for q in sp.questions() if q["business_id"] == biz_id]
    refs = sp.answers()
    tables, notes = Container().canonicalization().tables(sp.business_dir(biz_id), sp.rulebook())
    B = dm.Biz(tables, qs[0]["as_of_date"], notes, biz_id)
    stats = Counter()
    fails = []
    for q in qs:
        B.asof = dm._d(q["as_of_date"])
        rec, kind = solve(B, q)
        if rec is None:
            continue
        s = score_one(refs[q["id"]], rec)
        stats[(kind, s)] += 1
        if s != 1:
            fails.append((kind, q["question"], q["as_of_date"], rec.get("answer", rec.get("reason")),
                          refs[q["id"]].get("answer")))
    if verbose:
        print(biz_id, dict(sorted(stats.items())))
        for f in fails[:12]:
            print("   FAIL", f[0], "|", f[1], "| asof", f[2], "| got", json.dumps(f[3], ensure_ascii=False)[:120],
                  "| ref", json.dumps(f[4], ensure_ascii=False)[:120])
    return stats, fails
