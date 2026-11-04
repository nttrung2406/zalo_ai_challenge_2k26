"""The Biz entity: canonical tables of one business + identity rules (§3) and period selections (§1)."""
import difflib
import functools
import math
import re

import pandas as pd

from .errors import Unanswerable
from .parsing import is_walkin, norm_key, split_phone
from .periods import Period, _d

VALID = ("hoàn thành", "đang giao")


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
            cands = {n: k for n, k in cands.items() if k in set(among)}
        q = norm_key(text)
        if q in cands:
            return cands[q]
        # containment then fuzzy
        cont = [(len(n), k) for n, k in cands.items() if q and (q in n or n in q)]
        best = difflib.get_close_matches(q, list(cands), n=3, cutoff=0.6)
        if best:
            return cands[best[0]]
        if cont:
            return sorted(cont, reverse=True)[0][1]
        raise Unanswerable(f"không tìm thấy mặt hàng '{text}'")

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
        if "lines" in self.t:
            li = self.lines[self.lines.order_id.isin(o.order_id)]
            r = li.groupby("order_id")["amount"].sum()
            return r.reindex(o.order_id).fillna(0.0)
        if "revenue" in o.columns:
            return o.set_index("order_id")["revenue"]
        raise Unanswerable("không có dữ liệu doanh thu")
