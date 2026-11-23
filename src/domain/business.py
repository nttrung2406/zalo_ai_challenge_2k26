"""The Biz entity: canonical tables of one business + identity rules (§3) and period selections (§1)."""
import difflib
import functools
import math
import re

import pandas as pd

from .errors import Unanswerable
from .parsing import is_walkin, norm_key, split_phone
from .synonyms import canon_name, match_score
from .periods import Period, _d

# Statuses of the orders the rulebook counts (§1). A list mutated in place by set_counted_statuses(), so modules that
# imported VALID see the rulebook in use: the public rulebook drops returned orders, the private one counts them.
VALID = ["hoàn thành", "đang giao"]
_RETURNS_DROPPED = re.compile(r"không\W*huỷ\W*(và|,)\W*không\W*trả\s+hàng", re.I)
_RETURNS_COUNTED = re.compile(r"đơn\s+tính\s+là\s+đơn\s+không\s+huỷ\W+(gồm|kể cả|tính cả)\s+(cả\s+)?đơn\s+trả\s+hàng", re.I)


def returns_counted(rulebook):
    """True when the rulebook counts returned orders as orders (§1 'Đơn tính là đơn không huỷ, gồm đơn trả hàng');
    False for the public/train rulebook ('đơn không huỷ và không trả hàng') and when unsure."""
    if not rulebook or _RETURNS_DROPPED.search(rulebook):
        return False
    return bool(_RETURNS_COUNTED.search(rulebook))


def set_counted_statuses(rulebook):
    """Install the counted-order statuses of this rulebook; returns them."""
    VALID[:] = ["hoàn thành", "đang giao"] + (["trả hàng"] if returns_counted(rulebook) else [])
    return list(VALID)
# table -> the date a row happens on (rows after the as-of date are hidden from answer programs)
_EVENT_DATES = {"orders": "order_date", "lines": "order_date", "payments": "pay_time", "purchases": "receipt_date",
                "returns": "return_time", "stock_moves": "time", "expenses": "date", "cash_shifts": "date",
                "warranty": "date", "deliveries": "delivery_date", "customers": "register_date",
                "lots": "receipt_date", "price_history": "start_date", "debts": "date"}


class Biz:
    def __init__(self, tables, asof, notes="", biz_id=""):
        self.t = tables
        self.asof = _d(asof)
        self.notes = notes
        self.biz_id = biz_id
        self._prep()

    # convenient table access; B.metric(...) is accepted as metric(B, ...) (LLM code often writes it that way)
    def __getattr__(self, k):
        t = self.__dict__.get("t", {})
        if k in t:
            return t[k]
        if not k.startswith("_"):
            from . import rules
            fn = getattr(rules, k, None)
            if callable(fn) and not isinstance(fn, type) and getattr(fn, "__module__", "").startswith(__package__):
                return functools.partial(fn, self)
        raise AttributeError(k)

    def restrict_to_asof(self):
        """Hide what has not happened yet on `asof`: event rows dated later, child rows of later orders, and
        installment / debt-book payments made later. Schedules (due dates, expiry) are kept as written."""
        cut = self.asof + pd.Timedelta(days=1)  # some dates carry a time of day
        t = dict(self.t)
        for name, col in _EVENT_DATES.items():
            df = t.get(name)
            if df is not None and col in df.columns and pd.api.types.is_datetime64_any_dtype(df[col]):
                t[name] = df[~(df[col] >= cut)]
        later = set(self.t["orders"]["order_id"]) - set(t["orders"]["order_id"])
        if later:
            for name, df in t.items():
                if name != "orders" and "order_id" in df.columns:
                    t[name] = df[~df["order_id"].astype(str).isin(later)]
        for name in ("installments", "debts"):
            df = t.get(name)
            if df is not None and "paid_date" in df.columns and pd.api.types.is_datetime64_any_dtype(df["paid_date"]):
                late = df["paid_date"] >= cut
                if late.any():
                    df = df.copy()
                    if "paid_amount" in df.columns:
                        df.loc[late, "paid_amount"] = float("nan")
                    df.loc[late, "paid_date"] = pd.NaT
                    t[name] = df
        self.t = t
        return self

    def has(self, table, *cols):
        return table in self.t and all(c in self.t[table].columns for c in cols)

    def _prep(self):
        o = self.t["orders"].copy()
        o["order_date"] = pd.to_datetime(o["order_date"]).dt.normalize()
        o["order_id"] = o["order_id"].astype(str)
        if "customer_id" in o.columns:
            o["customer_id"] = o["customer_id"].where(o["customer_id"].notna() & (o["customer_id"].astype(str).str.strip() != ""), None)
        self.t["orders"] = o
        self._name2code = self._catalog_name_map()
        if "lines" in self.t:
            li = self.t["lines"].copy()
            li["order_id"] = li["order_id"].astype(str)
            if "factor" not in li.columns:
                li["factor"] = 1.0
            li["factor"] = li["factor"].fillna(1.0)
            if "qty_base" not in li.columns:
                li["qty_base"] = li["qty"] * li["factor"]
            if "is_fee" not in li.columns:
                li["is_fee"] = li["product_name"].astype(str).map(lambda s: norm_key(s) in ("phi phuc vu", "service fee", "phi dich vu"))
            li["is_fee"] = li["is_fee"].fillna(False).astype(bool)
            cols = [c for c in ("order_date", "order_time", "status", "customer_id", "customer_name", "customer_group",
                                "staff", "staff_id", "channel", "payment_method", "branch") if c in o.columns]
            li = li.drop(columns=[c for c in cols if c in li.columns]).merge(o[["order_id"] + cols], on="order_id", how="left")
            li["pkey"] = self._pkey(li)
            self.t["lines"] = li
        # customer key (§3 Xác định khách)
        o["ckey"] = self._ckey(o)
        self.t["orders"] = o
        if "lines" in self.t:
            self.t["lines"]["ckey"] = self.t["lines"]["order_id"].map(o.set_index("order_id")["ckey"])
        self.has_customer_codes = "customer_id" in o.columns and o["customer_id"].notna().any()
        # data range
        self.data_start = o["order_date"].min()
        self.data_end = o["order_date"].max()

    def _catalog_name_map(self):
        """normalized name / alias -> product code, when the catalog has codes."""
        if not self.has("products", "product_code", "product_name"):
            return {}
        m = {}
        for _, r in self.products.iterrows():
            code = r["product_code"]
            if code is None or (isinstance(code, float) and math.isnan(code)):
                continue
            names = [r["product_name"]]
            al = r.get("aliases")
            if isinstance(al, (list, tuple)):
                names += list(al)
            elif isinstance(al, str):
                names += re.split(r"[,;]", al)
            for n in names:
                k = norm_key(n)
                if k:
                    m.setdefault(k, code)
        return m

    def _pkey(self, df):
        """Product key: code if the row has one, else the catalog code of its name, else 'N:'+normalized name."""
        names = df["product_name"].map(norm_key) if "product_name" in df.columns else pd.Series("", index=df.index)
        by_name = names.map(lambda k: self.__dict__.get("_name2code", {}).get(k))
        key = by_name.where(by_name.notna(), "N:" + names)
        if "product_code" in df.columns:
            code = df["product_code"].astype(object)
            key = code.where(code.notna(), key)
        return key

    def _ckey(self, o):
        if "customer_id" in o.columns and o["customer_id"].notna().any():
            return o["customer_id"].map(lambda v: None if v is None or (isinstance(v, float) and math.isnan(v)) else str(v))
        if "customer_name" not in o.columns:
            return pd.Series([None] * len(o), index=o.index)

        def k(n):
            if is_walkin(n):
                return None
            name, _ = split_phone(n)
            key = norm_key(name)
            return None if not key or is_walkin(key) else "C:" + key
        return o["customer_name"].map(k)

    # ---------------------------------------------------------------- names
    def customer_name(self, ckey):
        o = self.orders
        if self.has("customers", "customer_id", "customer_name") and not str(ckey).startswith("C:"):
            r = self.customers[self.customers.customer_id.astype(str) == str(ckey)]
            if len(r):
                return r.customer_name.iloc[0]
        if "customer_name" in o.columns:
            names = o.loc[o.ckey == ckey, "customer_name"].dropna()
            if len(names):
                return split_phone(names.mode().iloc[0])[0]
        return str(ckey)

    def product_name(self, pkey):
        if self.has("products", "product_code", "product_name") and not str(pkey).startswith("N:"):
            r = self.products[self.products.product_code.astype(str) == str(pkey)]
            if len(r):
                return r.product_name.iloc[0]
        if "lines" in self.t:
            names = self.lines.loc[self.lines.pkey == pkey, "product_name"].dropna()
            if len(names):
                return names.mode().iloc[0]
        return str(pkey)[2:] if str(pkey).startswith("N:") else str(pkey)

    def product_code(self, pkey):
        return None if str(pkey).startswith("N:") else pkey

    # ---------------------------------------------------------------- lookup
    def find_product(self, text, among=None):
        """Resolve a product mentioned in a question to its pkey (code or 'N:<normalized name>')."""
        cands = {}
        if self.has("products", "product_name"):
            for _, r in self.products.iterrows():
                key = r["product_code"] if "product_code" in r and pd.notna(r.get("product_code")) else "N:" + norm_key(r["product_name"])
                names = [r["product_name"]]
                al = r.get("aliases")
                if isinstance(al, (list, tuple)):
                    names += list(al)
                elif isinstance(al, str):
                    names += re.split(r"[,;]", al)
                if "product_code" in r and pd.notna(r.get("product_code")):
                    names.append(r["product_code"])
                for n in names:
                    if n is not None and str(n).strip():
                        cands.setdefault(norm_key(n), key)
        if "lines" in self.t:
            u = self.lines[["pkey", "product_name"]].drop_duplicates()
            for k, n in zip(u.pkey, u.product_name):
                cands.setdefault(norm_key(n), k)
        if among is not None:
            among = set(among)
            cands = {n: k for n, k in cands.items() if k in among}
        q = norm_key(text)
        if q in cands:
            return cands[q]
        # synonym layer (lạc = đậu phộng, lợn = heo, rán = chiên, ...) then token-overlap scoring
        canon = {}
        for n, k in cands.items():
            canon.setdefault(canon_name(n), k)
        cq = canon_name(text)
        if cq in canon:
            return canon[cq]
        scored = sorted(((match_score(cq, n), -abs(len(n) - len(cq)), n) for n in canon), reverse=True)
        if scored and scored[0][0] >= 0.55:
            return canon[scored[0][2]]
        raise Unanswerable(f"không tìm thấy mặt hàng '{text}'")

    def find_products(self, text, among=None):
        """All pkeys whose name contains every token of `text` (after synonyms), e.g. 'iPhone 13' -> every variant."""
        cq = canon_name(text)
        out = set()
        names = []
        if self.has("products", "product_name"):
            names += [(n, k) for n, k in zip(self.products.product_name, self._pkey(self.products))]
        if "lines" in self.t:
            u = self.lines[["pkey", "product_name"]].drop_duplicates()
            names += list(zip(u.product_name, u.pkey))
        qt = cq.split()
        for n, k in names:
            ct = canon_name(n).split()
            if qt and all(t in ct for t in qt):
                out.add(k)
        if among is not None:
            out &= set(among)
        if not out:
            raise Unanswerable(f"không tìm thấy mặt hàng '{text}'")
        return out

    def find_customer(self, text):
        q = norm_key(split_phone(text)[0])
        o = self.orders[self.orders.ckey.notna()]
        names = {}
        if self.has("customers", "customer_id", "customer_name") and self.has_customer_codes:
            for i, n in zip(self.customers.customer_id.astype(str), self.customers.customer_name):
                names.setdefault(norm_key(split_phone(n)[0]), i)
                names.setdefault(norm_key(i), i)
        if "customer_name" in o.columns:
            for k, n in zip(o.ckey, o.customer_name):
                names.setdefault(norm_key(split_phone(n)[0]), k)
        if q in names:
            return names[q]
        best = difflib.get_close_matches(q, list(names), n=1, cutoff=0.8)
        if best:
            return names[best[0]]
        raise Unanswerable(f"không tìm thấy khách '{text}'")

    def products_in_group(self, group):
        """pkeys whose catalog group equals `group` exactly (normalized case/space only)."""
        if not self.has("products", "group"):
            raise Unanswerable("không có cột nhóm hàng")
        p = self.products
        g = norm_key(group)
        m = p["group"].map(norm_key) == g
        if not m.any():
            raise Unanswerable(f"không có nhóm hàng '{group}'")
        if "product_code" in p.columns and p["product_code"].notna().any():
            return set(p.loc[m, "product_code"])
        return set("N:" + p.loc[m, "product_name"].map(norm_key))

    # ---------------------------------------------------------------- core selections
    def check_period(self, p):
        """Unanswerable when the period lies entirely outside the shop's data range."""
        end = min(p.end, self.asof)
        if p.start > self.asof or end < self.data_start or p.start > self.data_end:
            raise Unanswerable(f"kỳ {p} nằm ngoài khoảng dữ liệu {self.data_start.date()}..{self.data_end.date()}")
        return Period(p.start, end, p.label)

    def orders_in(self, p=None, valid=True, check=True):
        o = self.orders
        o = o[o.order_date <= self.asof]
        if p is not None:
            if check:
                p = self.check_period(p)
            o = o[(o.order_date >= p.start) & (o.order_date <= p.end)]
        if valid:
            o = o[o.status.isin(VALID)]
        return o

    def lines_in(self, p=None, valid=True, check=True, items_only=False):
        if "lines" not in self.t:
            raise Unanswerable("dữ liệu không có chi tiết mặt hàng")
        li = self.lines
        li = li[li.order_date <= self.asof]
        if p is not None:
            if check:
                p = self.check_period(p)
            li = li[(li.order_date >= p.start) & (li.order_date <= p.end)]
        if valid:
            li = li[li.status.isin(VALID)]
        if items_only:
            li = li[~li.is_fee]
        return li

    def order_revenue(self, p=None, valid=True):
        """Series order_id -> revenue (§1)."""
        o = self.orders_in(p, valid=valid)
        has_rev = "revenue" in o.columns and self.orders["revenue"].notna().any()
        if "lines" in self.t and not self._lines_without_money():
            li = self.lines[self.lines.order_id.isin(o.order_id)]
            r = li.groupby("order_id")["amount"].sum(min_count=1).reindex(o.order_id)
            if has_rev:  # orders whose lines carry no amount (e.g. one money cell per repair ticket)
                r = r.where(r.notna(), o.set_index("order_id")["revenue"].reindex(r.index))
            return r.fillna(0.0)
        if has_rev:
            return o.set_index("order_id")["revenue"].fillna(0.0)
        raise Unanswerable("không có dữ liệu doanh thu")

    def _lines_without_money(self):
        """True when the line table carries no money at all (amount absent / all NaN / all 0) but orders.revenue does."""
        if "revenue" not in self.orders.columns or not self.orders["revenue"].notna().any():
            return False
        a = self.lines["amount"] if "amount" in self.lines.columns else None
        return a is None or a.isna().all() or float(a.fillna(0).abs().sum()) == 0.0
