"""Free-form mode for businesses whose records are not sales orders with item lines.

1. BusinessClassifier: one cached LLM call decides "sales" (canonical orders/lines loader) or "other".
2. FreeformLoaderService: the LLM writes a cleaning module `load(raw) -> {name: DataFrame}` + NOTES with no fixed
   schema; it is run, profiled and reviewed (errors, empty / unparsed columns) for a few rounds; the code is cached.
Answer programs then work on these tables (domain.free_business.FreeBiz).
"""
import json
import os
import re
import time
import traceback

import pandas as pd

from ..domain.free_business import free_summary
from .llm_text import extract_code, extract_json
from .profiling import profile_tables
from .prompts.answer import raw_overview
from .prompts.freeform import SYSTEM, classify_prompt, free_loader_prompt, free_review_prompt

MODE_ENV = "DM_FREEFORM"  # auto (classifier decides) | always | never


def compact_profile(raw, limit=60000):
    """profile_tables (computed once: it is slow on big files), cut per table to fit the prompt budget."""
    p = profile_tables(raw, max_cols_examples=4)
    if len(p) <= limit:
        return p
    blocks = p.split("\n### ")
    per = max(1500, limit // max(1, len(blocks)))
    out = "\n### ".join(b if len(b) <= per else b[:per] + "\n  ... (table profile truncated)" for b in blocks)
    return out[:limit]


class BusinessClassifier:
    def __init__(self, llm, raw_source, cache_dir, log=print):
        self.llm, self.raw_source, self.log = llm, raw_source, log
        self.dir = os.path.join(cache_dir, "kinds")

    def kind(self, biz_dir):
        """-> {"kind": "sales"|"other", "industry": str, "why": str}; cached per business."""
        mode = os.environ.get(MODE_ENV, "auto").lower()
        if mode in ("always", "never"):
            return {"kind": "other" if mode == "always" else "sales", "industry": "", "why": f"{MODE_ENV}={mode}"}
        biz_id = os.path.basename(os.path.normpath(biz_dir))
        path = os.path.join(self.dir, biz_id + ".json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        res = {"kind": "sales", "industry": "", "why": "classifier failed: default"}
        try:
            raw = self.raw_source.load_raw(biz_dir)
            text, _ = self.llm.generate(classify_prompt(biz_id, self.raw_source.readme(biz_dir) or "(no README)",
                                                        raw_overview(raw, max_keys=40, rows=4)),
                                        system=SYSTEM, temperature=0.0, tag=f"classify:{biz_id}")
            got = extract_json(text)
            if isinstance(got, dict) and got.get("kind") in ("sales", "other"):
                res = {"kind": got["kind"], "industry": str(got.get("industry", "")), "why": str(got.get("why", ""))}
        except Exception as e:  # noqa: BLE001
            self.log(f"[{biz_id}] classifier error: {e!r}")
            return res  # not cached: retried next run
        os.makedirs(self.dir, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False)
        self.log(f"[{biz_id}] kind={res['kind']} ({res['industry']}): {res['why']}")
        return res


def run_free_loader(code, raw):
    from ..domain.raw_tables import loader_namespace
    ns = loader_namespace()
    exec(compile(code, "<free_loader>", "exec"), ns)
    tables = ns["load"](raw)
    if not isinstance(tables, dict):
        raise TypeError(f"load(raw) must return a dict of DataFrames, got {type(tables).__name__}")
    return {str(k): v for k, v in tables.items()}, str(ns.get("NOTES", ""))


def free_problems(tables):
    """Deterministic problems of a free-form result."""
    probs = []
    frames = {k: v for k, v in tables.items() if isinstance(v, pd.DataFrame)}
    if not frames:
        return ["load(raw) returned no DataFrame"]
    for k, v in tables.items():
        if not isinstance(v, pd.DataFrame):
            probs.append(f"table {k!r} is a {type(v).__name__}, not a DataFrame")
    for name, df in frames.items():
        if len(df) == 0:
            probs.append(f"table {name!r} has 0 rows")
            continue
        empty = [c for c in df.columns if df[c].isna().all()]
        if empty:
            probs.append(f"table {name!r}: columns entirely empty (parse failure or wrong column?): {empty[:12]}")
        for c in df.columns:
            s = df[c]
            lc = str(c).lower()
            texty = s.dtype == object or pd.api.types.is_string_dtype(s)
            if texty and re.search(r"(^|_)(date|ngay|day)($|_)", lc):
                probs.append(f"table {name!r}: column {c!r} looks like a date but is not datetime64")
            if texty and re.search(r"(^|_)(amount|money|price|tien|total|fee|paid)($|_)", lc):
                bad = s.dropna().map(lambda x: not isinstance(x, (int, float))).sum()
                if bad:
                    probs.append(f"table {name!r}: money column {c!r} has {int(bad)} non-numeric values")
    return probs


class FreeformLoaderService:
    def __init__(self, llm, raw_source, store_dir, log=print, rounds=3):
        self.llm, self.raw_source, self.log, self.rounds = llm, raw_source, log, rounds
        self.dir = store_dir

    def _path(self, biz_id):
        return os.path.join(self.dir, f"{biz_id}.free.py")

    def tables(self, biz_dir, rulebook):
        """-> (tables, notes) of the cached or newly generated free-form loader."""
        biz_id = os.path.basename(os.path.normpath(biz_dir))
        raw = self.raw_source.load_raw(biz_dir)
        code = self.ensure(biz_dir, rulebook, raw)
        return run_free_loader(code, raw)

    def ensure(self, biz_dir, rulebook, raw=None):
        biz_id = os.path.basename(os.path.normpath(biz_dir))
        if os.path.exists(self._path(biz_id)):
            with open(self._path(biz_id), encoding="utf-8") as f:
                return f.read()
        raw = raw if raw is not None else self.raw_source.load_raw(biz_dir)
        readme = self.raw_source.readme(biz_dir) or "(no README)"
        convo = [{"role": "user", "text": free_loader_prompt(biz_id, readme, compact_profile(raw), rulebook)}]
        best, best_key, code = None, None, None
        for rnd in range(self.rounds):
            t0 = time.time()
            text, model = self.llm.generate(convo, system=SYSTEM, temperature=0.2, tag=f"free_loader:{biz_id}:{rnd}")
            if rnd > 0 and text.strip().upper().startswith("KEEP"):
                break
            code = extract_code(text)
            err, tables, notes = None, None, ""
            try:
                tables, notes = run_free_loader(code, dict(raw))
            except Exception:  # noqa: BLE001
                err = traceback.format_exc(limit=-4)[-2500:]
            probs = free_problems(tables) if err is None else ["ERROR"]
            key = (err is None, -len(probs), sum(len(v) for v in (tables or {}).values() if hasattr(v, "__len__")))
            if best_key is None or key > best_key:
                best, best_key = code, key
            self.log(f"[{biz_id}] free loader round {rnd} model={model} error={err is not None} "
                     f"problems={len(probs)} {time.time() - t0:.0f}s")
            if err is None and not probs and rnd > 0:
                break
            report = (f"ERROR:\n{err}" if err else
                      ("PROBLEMS:\n" + "\n".join("- " + p for p in probs) + "\n\n" if probs else "") +
                      f"TABLES:\n{free_summary(tables, max_chars=8000)}\n\nNOTES:\n{notes[:3000]}")
            convo += [{"role": "model", "text": f"```python\n{code}\n```"},
                      {"role": "user", "text": free_review_prompt(report)}]
        os.makedirs(self.dir, exist_ok=True)
        with open(self._path(biz_id), "w", encoding="utf-8") as f:
            f.write(best or "def load(raw):\n    return {}\nNOTES = 'free-form loader failed'\n")
        return best
