"""Stage A use case: have the LLM write a loader converting one business's raw files into the canonical tables.

Loop: generate -> run -> validate/summarize -> review (multi-turn, keeps context) -> keep the best-scoring version.
Whole-generation retries with stronger models when no round runs cleanly.
"""
import os
import time
import traceback

import pandas as pd

from ..domain.schema import summarize, validate
from .llm_text import extract_code
from .profiling import profile_tables
from .prompts.loader import SYSTEM, loader_prompt, review_prompt


class TrackingRaw(dict):
    """Raw tables dict that records which keys the loader reads."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.used = set()

    def __getitem__(self, k):
        self.used.add(k)
        return super().__getitem__(k)

    def get(self, k, default=None):
        self.used.add(k)
        return super().get(k, default)


def unused_files(raw):
    """Data files (all their sheets) of >= 20 rows that the loader never read."""
    by_file = {}
    for k, df in dict.items(raw):
        by_file.setdefault(k.split("::")[0], []).append((k, len(df)))
    return [f for f, ks in by_file.items()
            if not any(k in raw.used for k, _ in ks) and sum(n for _, n in ks) >= 20]


def score_tables(tables, probs, err):
    """Higher is better: (runs, -problems, rows in orders+lines, number of non-empty tables)."""
    if err or not isinstance(tables, dict):
        return (0, -99, 0, 0)
    rows = sum(len(tables[k]) for k in ("orders", "lines") if isinstance(tables.get(k), pd.DataFrame))
    nonempty = sum(1 for v in tables.values() if isinstance(v, pd.DataFrame) and len(v))
    return (1, -len(probs), rows, nonempty)


def execution_report(tables, notes, err=None):
    if err:
        return "ERROR while running load(raw):\n" + err[-4000:]
    try:
        return _report(tables, notes)
    except Exception:  # noqa: BLE001
        return "ERROR while summarizing the returned tables (bad structure?):\n" + traceback.format_exc()[-3000:]


def _report(tables, notes):
    probs = validate(tables)
    s = []
    if probs:
        s.append("SCHEMA PROBLEMS:\n" + "\n".join("- " + p for p in probs))
    s.append("TABLE SUMMARY:\n" + summarize(tables))
    o = tables.get("orders")
    if isinstance(o, pd.DataFrame) and "order_date" in o.columns and pd.api.types.is_datetime64_any_dtype(o["order_date"]):
        m = o.groupby(o.order_date.dt.to_period("M")).size()
        s.append("orders per month: " + ", ".join(f"{k}:{v}" for k, v in m.items()))
        if "status" in o.columns:
            s.append("status by month (first 3 months): " + str(
                o[o.order_date.dt.to_period("M").isin(m.index[:3])].groupby([o.order_date.dt.to_period("M"), "status"]).size().to_dict()))
    li = tables.get("lines")
    if isinstance(li, pd.DataFrame) and len(li):
        s.append("lines sample:\n" + li.head(8).to_string(max_colwidth=30))
        if {"qty", "unit_price", "amount"} <= set(li.columns):
            disc = li["line_discount"].fillna(0) if "line_discount" in li.columns else 0
            mism = (li["qty"] * li["unit_price"] - disc - li["amount"]).abs() > 1
            s.append(f"lines where amount != qty*unit_price - line_discount: {int(mism.sum())} of {len(li)}")
            if mism.any():
                s.append(li[mism].head(5).to_string(max_colwidth=30))
    if isinstance(o, pd.DataFrame):
        s.append("orders sample:\n" + o.head(6).to_string(max_colwidth=25))
    s.append("NOTES:\n" + str(notes)[:3000])
    return "\n\n".join(s)


class LoaderGenerationService:
    def __init__(self, llm, raw_source, repo, runner, log=print, max_rounds=4):
        self.llm = llm
        self.raw_source = raw_source
        self.repo = repo
        self.runner = runner
        self.log = log
        self.max_rounds = max_rounds

    def ensure(self, biz_dir, rulebook, force=False):
        """Return the loader code for a business, generating it if missing (or if force)."""
        biz_id = os.path.basename(os.path.normpath(biz_dir))
        code = None if force else self.repo.get_code(biz_id)
        if code is not None:
            return code
        strong = [m for m in self.llm.models if "lite" not in m]
        best, best_score = None, None
        for attempt, models in enumerate((None, strong, strong)):
            code, score = self._generate_once(biz_dir, biz_id, rulebook, models, attempt)
            if best_score is None or score > best_score:
                best, best_score = code, score
            if score[0] == 1 and score[1] == 0:
                break
            self.log(f"[{biz_id}] attempt {attempt} not clean (score {score}); retrying from scratch")
        self.repo.save_code(biz_id, best)
        self.log(f"[{biz_id}] final loader score {best_score}")
        return best

    def _generate_once(self, biz_dir, biz_id, rulebook, models, attempt):
        readme = self.raw_source.readme(biz_dir) or "(no README)"
        raw = self.raw_source.load_raw(biz_dir)
        profile = profile_tables(raw)
        raw = TrackingRaw(raw)
        convo = [{"role": "user", "text": loader_prompt(biz_id, readme, profile, rulebook)}]
        text, model = self.llm.generate(convo, system=SYSTEM, temperature=0.2 + 0.2 * attempt,
                                        tag=f"loader:{biz_id}:{attempt}", models=models)
        code = extract_code(text)
        best, best_score = None, None
        for rnd in range(self.max_rounds):
            err, tables, notes = None, None, ""
            t0 = time.time()
            raw.used.clear()
            try:
                tables, notes = self.runner.run(code, raw)
            except Exception:  # noqa: BLE001
                err = traceback.format_exc()
            rep = execution_report(tables, notes, err)
            probs = validate(tables) if err is None else ["error"]
            if err is None:
                unused = unused_files(raw)
                if unused:
                    msg = (f"raw files never read by the loader: {unused}. Map them to canonical tables (purchases, "
                           f"stock, payments, expenses, shift reports...) or to an extra table described in NOTES.")
                    probs = probs + [msg]
                    rep = "SCHEMA PROBLEMS:\n- " + msg + "\n\n" + rep
            score = score_tables(tables, probs, err)
            self.log(f"[{biz_id}] round {rnd} model={model} problems={len(probs)} score={score} {time.time() - t0:.1f}s")
            self.repo.save_report(biz_id, f"a{attempt}r{rnd}", rep)
            regressed = best_score is not None and score < best_score
            if not regressed:
                best, best_score = code, score
            if rnd == self.max_rounds - 1:
                break
            convo.append({"role": "model", "text": f"```python\n{code}\n```"})
            if regressed:
                rep = ("This version is WORSE than your previous one (fewer rows or more problems):\n" + rep +
                       "\n\nGo back to your previous working version and only apply targeted fixes.")
            convo.append({"role": "user", "text": review_prompt(rep)})
            text, model = self.llm.generate(convo, system=SYSTEM, temperature=0.2,
                                            tag=f"loader-review{rnd}:{biz_id}:{attempt}", models=models)
            if text.strip().strip("`").strip().upper() == "OK" and not probs:
                break
            new = extract_code(text)
            if "def load" in new:
                code = new
            elif not probs:
                break
        return best, best_score
