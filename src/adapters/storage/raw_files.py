"""RawDataPort adapter: every data file of a business as raw DataFrames (header=None), cached as pickle.

Key of each table: "<file name>" for csv, "<file name>::<sheet>" for xlsx, "<file name>::<table>" for sqlite.
"""
import hashlib
import os
import pickle
import sqlite3
import unicodedata

import pandas as pd

def _fix_name(name):
    # some zips were extracted with cp437 mojibake: "Danh s├ích h├áng h├│a.xlsx"
    try:
        fixed = name.encode("cp437").decode("utf-8")
        return unicodedata.normalize("NFC", fixed)
    except (UnicodeEncodeError, UnicodeDecodeError):
        return unicodedata.normalize("NFC", name)


def data_files(biz_dir):
    out = []
    for fn in sorted(os.listdir(biz_dir)):
        if fn.lower().endswith((".csv", ".xlsx", ".xls", ".sqlite", ".db")):
            out.append((fn, _fix_name(fn)))
    return out


def _read_csv(path):
    for enc in ("utf-8-sig", "utf-8", "cp1258", "latin-1"):
        try:
            return pd.read_csv(path, header=None, dtype=str, keep_default_na=False, encoding=enc, sep=None,
                               engine="python")
        except UnicodeDecodeError:
            continue
    raise ValueError(f"cannot decode {path}")


class FileRawDataSource:
    def __init__(self, cache_dir):
        self.cache_dir = cache_dir

    def readme(self, biz_dir):
        p = os.path.join(biz_dir, "README.md")
        return open(p, encoding="utf-8").read() if os.path.exists(p) else ""

    def load_raw(self, biz_dir):
        return load_raw(biz_dir, self.cache_dir)

    def file_paths(self, biz_dir):
        """Map nice file name -> real path on disk."""
        return {nice: os.path.join(os.path.abspath(biz_dir), fn) for fn, nice in data_files(biz_dir)}


def load_raw(biz_dir, cache_dir):
    """Return {key: DataFrame(header=None)} for one business, cached."""
    biz_dir = os.path.abspath(biz_dir)
    sig = hashlib.md5("|".join(f"{f}:{os.path.getsize(os.path.join(biz_dir, f))}"
                               for f, _ in data_files(biz_dir)).encode() + biz_dir.encode()).hexdigest()[:12]
    os.makedirs(cache_dir, exist_ok=True)
    cp = os.path.join(cache_dir, f"raw_{os.path.basename(biz_dir)}_{sig}.pkl")
    if os.path.exists(cp):
        with open(cp, "rb") as f:
            return pickle.load(f)
    tables = {}
    for fn, nice in data_files(biz_dir):
        p = os.path.join(biz_dir, fn)
        low = fn.lower()
        if low.endswith(".csv"):
            tables[nice] = _read_csv(p)
        elif low.endswith((".xlsx", ".xls")):
            for sh, df in pd.read_excel(p, sheet_name=None, header=None, dtype=object).items():
                tables[f"{nice}::{sh}"] = df
        else:
            con = sqlite3.connect(p)
            names = [r[0] for r in con.execute("select name from sqlite_master where type in ('table','view')")]
            for t in names:
                tables[f"{nice}::{t}"] = pd.read_sql_query(f'select * from "{t}"', con)
            con.close()
    with open(cp, "wb") as f:
        pickle.dump(tables, f)
    return tables
