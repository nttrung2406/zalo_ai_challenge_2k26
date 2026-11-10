"""Stage A use case: have the LLM write a loader converting one business's raw files into the canonical tables.

Loop: generate -> run -> validate/summarize -> review (multi-turn, keeps context) -> keep the best-scoring version.
Once a version runs without schema problems, an independent auditor (see loader_audit) reconciles it against its own
parse of the raw files; discrepancies are fed back to the generator as review feedback, and every later version is
re-checked deterministically against the same audit metrics.
Whole-generation retries with stronger models when no round runs cleanly.
"""
import os
import re
import time
import traceback

import pandas as pd

from ..domain.parsing import norm_key, parse_date, split_qty_unit
from ..domain.schema import quality_warnings, summarize, validate
from .llm_text import extract_code
from .loader_audit import audit_facts, compare_metrics
from .profiling import detect_header, header_names, profile_tables
from .prompts.loader import LIBRARY_SEED_NOTE, SYSTEM, audit_review_prompt, loader_prompt, review_prompt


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


FINALIZER_MARK = "# --- appended by the pipeline: deterministic clean-up of the returned tables ---"
FINALIZER = FINALIZER_MARK + """
if not globals().get("_dm_finalized"):
    _dm_finalized = True
    _dm_inner_load = load

    def load(raw):
        return finalize_tables(_dm_inner_load(raw))
"""


def with_finalizer(code):
    """Loader code plus a wrapper that drops empty optional tables and all-NaN columns (schema.finalize_tables)."""
    return code if FINALIZER_MARK in code else code.rstrip() + "\n\n\n" + FINALIZER


def strip_finalizer(code):
    return code.split(FINALIZER_MARK)[0].rstrip() + "\n" if code and FINALIZER_MARK in code else code


def unused_files(raw):
    """Data files (all their sheets) of >= 20 rows that the loader never read."""
    by_file = {}
    for k, df in dict.items(raw):
        by_file.setdefault(k.split("::")[0], []).append((k, len(df)))
    return [f for f, ks in by_file.items()
            if not any(k in raw.used for k, _ in ks) and sum(n for _, n in ks) >= 20]


def row_allowance(facts):
    """Rows a loader may legitimately drop: duplicates / subtotal / header / sparse rows the profile counted."""
    n = 0
    for line in (facts or "").splitlines():
        m = re.match(r"\s*!!\s*(\d+)\s+(.*)", line)
        if m and re.search(r"DUPLICATE|SUBTOTAL|SUMMARY|HEADER|SPARSE", m.group(2), re.I):
            n += int(m.group(1))
    return n


def score_tables(tables, probs, err, disc=(), warns=()):
    """Higher is better: (runs, -schema problems, -audit discrepancies, -quality warnings, rows in orders+lines,
    number of non-empty tables)."""
    if err or not isinstance(tables, dict):
        return (0, -99, -99, -99, 0, 0)
    rows = sum(len(tables[k]) for k in ("orders", "lines") if isinstance(tables.get(k), pd.DataFrame))
    nonempty = sum(1 for v in tables.values() if isinstance(v, pd.DataFrame) and len(v))
    return (1, -len(probs), -len(disc), -len(warns), rows, nonempty)


def _canonical_values(tables, limit=200000):
    vals = set()
    for df in tables.values():
        if not isinstance(df, pd.DataFrame):
            continue
        for c in df.columns:
            if df[c].dtype == object or pd.api.types.is_string_dtype(df[c]):
                u = df[c].dropna().astype(str).unique()[:limit]
                vals.update(norm_key(v) for v in u)
    return vals


def unrepresented_columns(raw, tables, min_fill=0.3, max_report=8):
    """Well-filled raw text columns none of whose values appear in any canonical table: the loader dropped
    information (e.g. salesperson, gender, address, channel) that questions may need."""
    if not isinstance(tables, dict):
        return []
    have = _canonical_values(tables)
    out, seen = [], set()
    for key, df in dict.items(raw):
        if df is None or len(df) < 20:
            continue
        sql = ".sqlite::" in key or ".db::" in key
        h = None if sql else detect_header(df)
        cols = list(df.columns) if sql else header_names(df, h)
        data = df if sql else df.iloc[h + 1:]
        for j, name in enumerate(cols):
            if name in seen:
                continue
            ser = data[name] if sql else data.iloc[:, j]
            nn = ser.dropna()
            nn = nn[nn.map(lambda v: isinstance(v, str) and bool(v.strip()))]
            if len(nn) < min_fill * len(ser) or len(nn) < 20:
                continue
            sv = nn.astype(str)
            if sv.str.fullmatch(r"[-+\d.,:/ đk%trTR]+").mean() > 0.8:  # money / numbers / dates are transformed
                continue
            uniq = sv.drop_duplicates()
            if not 2 <= len(uniq) <= 5000:
                continue
            raw_sample = uniq.sample(min(30, len(uniq)), random_state=0)
            def _numberish(v):
                q, unit = split_qty_unit(v)
                return (not pd.isna(q) and (unit is None or len(unit) <= 6)) or not pd.isna(parse_date(v, 2025))
            numberish = raw_sample.map(_numberish)
            if numberish.mean() > 0.7:  # quantities with units ('1 cây'), dates written as text: transformed values
                continue
            sample = raw_sample.map(norm_key)
            if sample.map(lambda v: v in have).mean() < 0.2:
                seen.add(name)
                out.append(f"raw column {name!r} ({key}) is not represented in any canonical table "
                           f"(e.g. {list(uniq.head(4))}); map it if questions could use it (staff, gender, "
                           f"address, channel, group, note...) or explain in NOTES why it is irrelevant")
            if len(out) >= max_report:
                return out
    return out


def safe_warnings(tables):
    try:
        return quality_warnings(tables)
    except Exception as e:  # noqa: BLE001
        return [f"(quality check crashed on these tables: {type(e).__name__}: {e})"]


def profile_facts(profile, limit=40):
    """The table titles and '!!' fact lines of a raw profile (deterministic raw diagnostics)."""
    out, title = [], None
    for ln in profile.splitlines():
        if ln.startswith("### TABLE"):
            title = ln[:160]
        elif ln.lstrip().startswith("!!"):
            if title:
                out.append(title)
                title = None
            out.append(ln[:400])
    return "\n".join(out[:limit])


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
    warns = safe_warnings(tables) if not probs else []
    if warns:
        s.append("DATA QUALITY WARNINGS (fix them, or explain in NOTES why the raw data really is like this):\n" +
                 "\n".join("- " + w for w in warns))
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
    def __init__(self, llm, raw_source, repo, runner, log=print, max_rounds=4, auditor=None, audit_rounds=2,
                 matcher=None):
        self.matcher = matcher  # LoaderMatcher over the train loader library (None = always generate)
        self.llm = llm
        self.raw_source = raw_source
        self.repo = repo
        self.runner = runner
        self.log = log
        self.max_rounds = max_rounds
        self.auditor = auditor
        self.audit_rounds = audit_rounds

    def ensure(self, biz_dir, rulebook, force=False):
        """Return the loader code for a business, generating it if missing (or if force)."""
        biz_id = os.path.basename(os.path.normpath(biz_dir))
        code = None if force else self.repo.get_code(biz_id)
        if code is not None:
            return code
        seed = None
        if self.matcher is not None:
            raw = self.raw_source.load_raw(biz_dir)
            readme = self.raw_source.readme(biz_dir) or ""
            accepted, seed, report = self.matcher.match(biz_id, raw, readme, unused_files, unrepresented_columns,
                                                        tracking=TrackingRaw)
            self.repo.save_report(biz_id, "library", "\n".join(report) or "no similar library loader")
            if accepted is not None:
                self.log(f"[{biz_id}] using a library loader as is (no LLM)")
                self.repo.save_code(biz_id, with_finalizer(accepted))
                return with_finalizer(accepted)
        strong = [m for m in self.llm.models if "lite" not in m]
        best, best_score = None, None
        for attempt, models in enumerate((None, strong, strong)):
            code, score = self._generate_once(biz_dir, biz_id, rulebook, models, attempt,
                                              seed_code=seed if attempt == 0 else None)
            if best_score is None or score > best_score:
                best, best_score = code, score
            if score[0] == 1 and score[1] == 0:
                break
            self.log(f"[{biz_id}] attempt {attempt} not clean (score {score}); retrying from scratch")
        self.repo.save_code(biz_id, with_finalizer(best))
        self.log(f"[{biz_id}] final loader score {best_score}")
        return with_finalizer(best)  # same code as the repository returns later (tables cached under one key)

    def _generate_once(self, biz_dir, biz_id, rulebook, models, attempt, seed_code=None):
        readme = self.raw_source.readme(biz_dir) or "(no README)"
        raw = self.raw_source.load_raw(biz_dir)
        profile = profile_tables(raw)
        facts = profile_facts(profile)
        raw = TrackingRaw(raw)
        convo = [{"role": "user", "text": loader_prompt(biz_id, readme, profile, rulebook)}]
        if seed_code:  # a similar business's loader that runs but fails a check: repair it instead of writing anew
            code, model = strip_finalizer(seed_code), "library"
        else:
            text, model = self.llm.generate(convo, system=SYSTEM, temperature=0.2 + 0.2 * attempt,
                                            tag=f"loader:{biz_id}:{attempt}", models=models)
            code = extract_code(text)
        best, best_score, best_tables = None, None, None
        allow = row_allowance(facts)
        max_rows = 0  # most orders+lines rows produced by a clean version so far
        reviews_left, audits_left = self.max_rounds - 1, (self.audit_rounds if self.auditor else 0)
        repairs_left = 0  # extra schema-fix rounds granted after each audit-driven change
        audit = None  # (audit_code, metrics) once the auditor has run
        rechecked = False
        rnd = 0
        while True:
            err, tables, notes = None, None, ""
            t0 = time.time()
            raw.used.clear()
            try:
                tables, notes = self.runner.run(with_finalizer(code), raw)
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
            warns = safe_warnings(tables) if err is None and not probs else []
            if err is None and not probs:
                miss = unrepresented_columns(raw, tables)
                if miss:
                    warns = list(warns) + miss
                    rep = "UNMAPPED RAW COLUMNS:\n" + "\n".join("- " + m for m in miss) + "\n\n" + rep
            disc = []
            if err is None and not probs and self.auditor is not None:
                if audit is None:
                    audit = self.auditor.metrics(biz_id, readme, profile, rulebook, dict.copy(raw), models=models)
                    if best_tables is not None and audit[1] is not None:  # re-score the earlier best on equal terms
                        best_score = score_tables(best_tables, [], None, self._discrepancies(audit, best_tables),
                                                  safe_warnings(best_tables))
                disc = self._discrepancies(audit, tables)
                if disc and not rechecked and hasattr(self.auditor, "recheck"):
                    # the verifier must defend its numbers against the raw data before they reach the generator
                    rechecked = True
                    audit = self.auditor.recheck(biz_id, "\n".join("- " + d for d in disc), str(notes)[:3000],
                                                 dict.copy(raw), models=models)
                    disc = self._discrepancies(audit, tables)
            if facts:
                rep += "\n\nRAW FACTS from the profile (deterministic; your tables must reflect them):\n" + facts
            score = score_tables(tables, probs, err, disc, warns)
            self.log(f"[{biz_id}] round {rnd} model={model} problems={len(probs)} audit={len(disc)} "
                     f"warnings={len(warns)} score={score} {time.time() - t0:.1f}s")
            self.repo.save_report(biz_id, f"a{attempt}r{rnd}", rep + (
                "\n\nAUDIT DISCREPANCIES:\n" + "\n".join("- " + d for d in disc) if disc else ""))
            regressed = best_score is not None and score < best_score
            rows = score[4] if len(score) > 4 else 0
            lost_rows = err is None and not probs and max_rows and rows < max_rows - allow - 0.002 * max_rows
            if lost_rows:
                # agreeing with the auditor (or anything else) must not cost real data rows: an independent parse can
                # be wrong too, and rows beyond the measured duplicates/subtotals/headers are real sales
                regressed = True
                rep = (f"ROW LOSS: this version has {rows} orders+lines rows, the earlier version had {max_rows}; only "
                       f"about {allow} rows (duplicates/subtotals/headers/sparse rows counted in the raw profile) may "
                       f"be dropped. Real rows were lost: keep them; if the auditor disagrees, the auditor may be "
                       f"wrong.\n\n" + rep)
            if err is None and not probs:
                max_rows = max(max_rows, rows)
            if not regressed:
                best, best_score, best_tables = code, score, (tables if err is None else None)
            # choose the next feedback: schema errors first, then the auditor, then a general review
            if err is not None or probs or (warns and not disc):
                kind = "review" if reviews_left > 0 else None
                if kind is None and repairs_left > 0 and (err is not None or probs):
                    repairs_left -= 1
                    reviews_left += 1
                    kind = "review"
            elif disc:
                kind = "audit" if audits_left > 0 else ("review" if reviews_left > 0 and warns else None)
            else:
                kind = "review" if reviews_left > 0 else None
            if kind is None:
                break
            convo.append({"role": "model", "text": f"```python\n{code}\n```"})
            if regressed:
                rep = ("This version is WORSE than your previous one (more problems, audit discrepancies or fewer "
                       "rows):\n" + rep + "\n\nGo back to your previous working version and only apply targeted fixes.")
            if kind == "audit":
                audits_left -= 1
                repairs_left += 1
                d = "\n".join("- " + x for x in disc)
                f = audit_facts(audit[1])
                prompt = audit_review_prompt(rep, d + (f"\n(auditor facts: {f})" if f else ""), audit[0] or "")
            else:
                reviews_left -= 1
                prompt = review_prompt(rep)
            if seed_code and rnd == 0:  # first feedback on a borrowed library loader: say what it is
                prompt = LIBRARY_SEED_NOTE + prompt
            convo.append({"role": "user", "text": prompt})
            text, model = self.llm.generate(convo, system=SYSTEM, temperature=0.2,
                                            tag=f"loader-{kind}{rnd}:{biz_id}:{attempt}", models=models)
            rnd += 1
            if text.strip().strip("`").strip().upper() == "OK" and not probs:
                break
            new = extract_code(text)
            if "def load" in new:
                code = new
            elif not probs:
                break
        return best, best_score

    def _discrepancies(self, audit, tables):
        if audit is None or audit[1] is None:
            return []
        try:
            return compare_metrics(audit[1], tables)
        except Exception as e:  # noqa: BLE001
            self.log(f"audit comparison crashed: {type(e).__name__}: {e}")
            return []
