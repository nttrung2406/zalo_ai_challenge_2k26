"""Use case: get a business's tables and build the entity the answer programs work on.

Sales shops (orders with item lines) get the canonical tables (generating their loader on first use) -> Biz.
Other businesses (ledgers, grade books, payroll, rentals, pawn books...) and sales shops whose canonical loader fails
get free-form tables -> FreeBiz.
"""
import os

from ..domain.business import Biz
from ..domain.free_business import FreeBiz


class CanonicalizationService:
    def __init__(self, generator, raw_source, repo, runner, classifier=None, free_loader=None, log=print):
        self.generator = generator
        self.raw_source = raw_source
        self.repo = repo
        self.runner = runner
        self.classifier = classifier
        self.free_loader = free_loader
        self.log = log

    def tables(self, biz_dir, rulebook=None):
        """Return (tables, notes) of the canonical loader; cached per loader-code version."""
        biz_id = os.path.basename(os.path.normpath(biz_dir))
        code = self.generator.ensure(biz_dir, rulebook)
        cached = self.repo.get_tables(biz_id, code)
        if cached is not None:
            return cached
        tables, notes = self.runner.run(code, self.raw_source.load_raw(biz_dir))
        self.repo.save_tables(biz_id, code, tables, notes)
        return tables, notes

    def readme(self, biz_dir):
        return self.raw_source.readme(biz_dir)

    def kind(self, biz_dir):
        return self.classifier.kind(biz_dir) if self.classifier is not None else {"kind": "sales"}

    def business(self, biz_dir, asof, rulebook=None):
        biz_id = os.path.basename(os.path.normpath(biz_dir))
        kind = self.kind(biz_dir)
        if kind.get("kind") != "other" or self.free_loader is None:
            try:
                tables, notes = self.tables(biz_dir, rulebook)
                return Biz(tables, asof, notes, biz_id)
            except Exception as e:  # noqa: BLE001
                if self.free_loader is None:
                    raise
                self.log(f"[{biz_id}] canonical loader failed ({e!r}); falling back to free-form tables")
        tables, notes = self.free_loader.tables(biz_dir, rulebook)
        industry = kind.get("industry") or ""
        return FreeBiz(tables, asof, (f"Industry: {industry}\n" if industry else "") + notes, biz_id)
