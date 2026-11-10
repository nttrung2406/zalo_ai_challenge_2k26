"""Generator + independent auditor loop with a fake LLM (no network), plus deterministic checks."""
import pandas as pd

from src.adapters.sandbox.loader_runner import InProcessLoaderRunner
from src.adapters.storage.loader_repo import FileLoaderRepository
from src.application.loader_audit import LoaderAuditor, canonical_metrics, compare_metrics
from src.application.loader_generation import LoaderGenerationService, strip_finalizer
from src.application.profiling import profile_tables
from src.domain.schema import quality_warnings

# The classic bug: the sparse note column is forward-filled down the whole sheet, so every order after the first
# returned one is marked 'trả hàng'.
BUGGY = '''
def load(raw):
    df = table(raw, "sales.csv", 0)
    df["order"] = df["order"].ffill()
    df["note"] = df["note"].ffill()
    df["date"] = df["date"].ffill()
    o = df.groupby("order", sort=False).agg(order_date=("date", "first"), note=("note", "first")).reset_index()
    o = o.rename(columns={"order": "order_id"})
    o["order_date"] = date_series(o["order_date"])
    o["status"] = o["note"].map(lambda v: "trả hàng" if isinstance(v, str) else "hoàn thành")
    li = df.rename(columns={"order": "order_id", "item": "product_name"})
    li["qty"] = number_series(li["qty"])
    li["amount"] = money_series(li["amount"])
    return {"orders": o[["order_id", "order_date", "status"]], "lines": li[["order_id", "product_name", "qty", "amount"]]}
NOTES = "toy shop"
'''
FIXED = BUGGY.replace('    df["note"] = df["note"].ffill()\n',
                      '    df["note"] = df.groupby("order")["note"].transform("first")\n')

AUDIT = '''
def load(raw):
    df = table(raw, "sales.csv", 0)
    df["order"] = df["order"].ffill()
    df["date"] = date_series(df["date"].ffill())
    df["note"] = df.groupby("order")["note"].transform("first")
    df["amount"] = money_series(df["amount"])
    o = df.groupby("order").agg(d=("date", "first"), note=("note", "first"))
    o["st"] = o["note"].map(lambda v: "trả hàng" if isinstance(v, str) else "hoàn thành")
    obs = {}
    for (m, s), n in o.groupby([o.d.dt.strftime("%Y-%m"), "st"]).size().items():
        obs.setdefault(m, {})[s] = int(n)
    ok = o.index[o.st == "hoàn thành"]
    v = df[df.order.isin(ok)]
    rev = v.groupby(v.date.dt.strftime("%Y-%m"))["amount"].sum().to_dict()
    return {"orders_by_month_status": obs, "revenue_by_month": rev, "n_lines": len(df), "n_products": 2,
            "top_items": None, "payments_total": None, "purchases_total": None, "n_dup_rows": 0,
            "n_subtotal_rows": 0, "n_header_rows": 0, "notes": "note only on first row"}
'''

RAW = {"sales.csv": pd.DataFrame([
    ["order", "date", "item", "qty", "amount", "note"],
    ["O1", "01/01/2026", "A", "1", "100.000đ", None],
    [None, None, "B", "1", "50k", None],
    ["O2", "02/01/2026", "A", "1", "100.000đ", "trả lại hàng"],
    ["O3", "03/01/2026", "B", "2", "100k", None],
    ["O4", "04/01/2026", "A", "1", "100k", None],
])}


class FakeLLM:
    models = ["fake"]

    def __init__(self, recheck_reply="OK", audit=None):
        self.calls = []
        self.recheck_reply = recheck_reply
        self.audit = audit or AUDIT

    def generate(self, prompt, system=None, temperature=0.2, models=None, tag="", json_mode=False):
        self.calls.append(tag)
        if tag.startswith("audit-recheck"):
            assert "def load(raw):\n    df = table(raw" not in prompt[-1]["text"]  # discrepancies + notes only
            return self.recheck_reply, "fake"
        if tag.startswith("audit"):
            assert "def load" not in prompt[0]["text"].split("# README.md")[1]  # auditor never sees loader code
            return f"```python\n{self.audit}\n```", "fake"
        if tag.startswith("loader-audit"):
            assert "Discrepancies" in prompt[-1]["text"] and "trả hàng" in prompt[-1]["text"]
            return f"```python\n{FIXED}\n```", "fake"
        if tag.startswith("loader-review"):
            return "OK", "fake"
        return f"```python\n{BUGGY}\n```", "fake"


class FakeRaw:
    def load_raw(self, biz_dir):
        return RAW

    def readme(self, biz_dir):
        return "toy shop; note column marks returned orders"


def test_auditor_loop_fixes_forward_filled_status(tmp_path):
    llm, runner = FakeLLM(), InProcessLoaderRunner()
    repo = FileLoaderRepository(str(tmp_path / "loaders"), str(tmp_path))
    gen = LoaderGenerationService(llm, FakeRaw(), repo, runner, log=lambda m: None, max_rounds=2,
                                  auditor=LoaderAuditor(llm, runner, log=lambda m: None))
    code = gen.ensure(str(tmp_path / "biz_x"), "rules")
    assert strip_finalizer(code).strip() == FIXED.strip()
    assert [t.split(":")[0] for t in llm.calls] == ["loader", "audit0", "audit-recheck", "loader-audit0",
                                                     "loader-review1"]
    tables, _ = runner.run(code, RAW)
    assert tables["orders"]["status"].tolist() == ["hoàn thành", "trả hàng", "hoàn thành", "hoàn thành"]
    saved = repo.get_code("biz_x")
    assert "finalize_tables" in saved and runner.run(saved, RAW)[0]["orders"].shape == tables["orders"].shape


def test_wrong_auditor_corrects_itself_on_recheck(tmp_path):
    """A buggy auditor (counts every row as an order line twice) is challenged first; its revised script agrees with
    the correct loader, so the generator is never asked to 'fix' a correct loader."""
    wrong = AUDIT.replace('"n_lines": len(df)', '"n_lines": 2 * len(df)')
    llm, runner = FakeLLM(recheck_reply=f"```python\n{AUDIT}\n```", audit=wrong), InProcessLoaderRunner()
    llm_loader = FIXED
    repo = FileLoaderRepository(str(tmp_path / "loaders"), str(tmp_path))

    class Gen(FakeLLM):
        def generate(self, prompt, system=None, temperature=0.2, models=None, tag="", json_mode=False):
            if tag.startswith("loader:"):
                self.calls.append(tag)
                return f"```python\n{llm_loader}\n```", "fake"
            return super().generate(prompt, system, temperature, models, tag, json_mode)

    llm = Gen(recheck_reply=f"```python\n{AUDIT}\n```", audit=wrong)
    gen = LoaderGenerationService(llm, FakeRaw(), repo, runner, log=lambda m: None, max_rounds=2,
                                  auditor=LoaderAuditor(llm, runner, log=lambda m: None))
    assert strip_finalizer(gen.ensure(str(tmp_path / "biz_y"), "rules")).strip() == FIXED.strip()
    assert [t.split(":")[0] for t in llm.calls] == ["loader", "audit0", "audit-recheck", "loader-review0"]


def test_compare_metrics_reports_status_and_lines():
    runner = InProcessLoaderRunner()
    bad, _ = runner.run(BUGGY, RAW)
    good, _ = runner.run(FIXED, RAW)
    audit, _ = runner.run(AUDIT, RAW)
    assert compare_metrics(audit, good) == []
    d = compare_metrics(audit, bad)
    assert any("orders by status" in x for x in d) and any("revenue" in x for x in d)
    m = canonical_metrics(good)
    assert m["n_lines"] == 5 and m["orders_by_month_status"]["2026-01"]["trả hàng"] == 1


def test_quality_warnings_catch_known_loader_bugs():
    o = pd.DataFrame({"order_id": [f"O{i}" for i in range(60)], "order_date": pd.Timestamp("2026-01-01"),
                      "status": ["trả hàng"] * 40 + ["hoàn thành"] * 20, "customer_group": "lẻ", "x": None})
    li = pd.DataFrame({"order_id": [f"O{i}" for i in range(40, 60)] + ["O41"],
                       "product_name": ["product_name    Cà phê\nName: 3"] + ["A"] * 20, "qty": 1.0, "amount": 1.0})
    w = "\n".join(quality_warnings({"orders": o, "lines": li}))
    for k in ("entirely NaN", "stringified pandas", "same value 'lẻ'", "status 'trả hàng'", "have no lines",
              "identical in every column"):
        assert k in w, k


def test_profile_flags_sparse_note_and_duplicates():
    raw = {"s.csv": pd.DataFrame([["order", "item", "qty", "note"]] +
                                 [[f"O{i}", "A", "1", None] for i in range(60)] +
                                 [["O60", "B", "1", "trả lại hàng"], ["O60", "B", "1", "trả lại hàng"],
                                  ["order", "item", "qty", "note"]])}
    p = profile_tables(raw)
    assert "REPEATED HEADER" in p and "EXACT DUPLICATES" in p and "NEVER forward-fill" in p
    assert "'trả lại hàng'" in p


class SeedMatcher:
    """Stands in for LoaderMatcher: nothing accepted, BUGGY offered as the near-miss seed."""

    def match(self, biz_id, raw, readme, unused_files, unrepresented_columns, tracking=None):
        return None, BUGGY, ["library biz_z sim=0.90 column map: problems"]


def test_library_near_miss_is_repaired_instead_of_written_from_scratch(tmp_path):
    class SeedLLM(FakeLLM):
        def generate(self, prompt, system=None, temperature=0.2, models=None, tag="", json_mode=False):
            if tag.startswith("loader-"):
                self.first_review = getattr(self, "first_review", prompt[-1]["text"])
            return super().generate(prompt, system, temperature, models, tag, json_mode)

    llm, runner = SeedLLM(), InProcessLoaderRunner()
    repo = FileLoaderRepository(str(tmp_path / "loaders"), str(tmp_path))
    gen = LoaderGenerationService(llm, FakeRaw(), repo, runner, log=lambda m: None, max_rounds=2,
                                  auditor=LoaderAuditor(llm, runner, log=lambda m: None), matcher=SeedMatcher())
    code = gen.ensure(str(tmp_path / "biz_s"), "rules")
    assert not any(t.startswith("loader:") for t in llm.calls)  # no from-scratch generation call
    assert "NOT written for this business" in llm.first_review
    assert strip_finalizer(code).strip() == FIXED.strip()  # the audit loop still repaired the seed
    assert "library biz_z" in open(tmp_path / "loaders" / "biz_s.library.report.txt").read()
