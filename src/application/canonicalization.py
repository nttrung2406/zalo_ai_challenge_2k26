"""Use case: get a business's canonical tables (generating its loader on first use) and build the Biz entity."""
import os

from ..domain.business import Biz


class CanonicalizationService:
    def __init__(self, generator, raw_source, repo, runner):
        self.generator = generator
        self.raw_source = raw_source
        self.repo = repo
        self.runner = runner

    def tables(self, biz_dir, rulebook=None):
        """Return (tables, notes); cached per loader-code version."""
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

    def business(self, biz_dir, asof, rulebook=None):
        biz_id = os.path.basename(os.path.normpath(biz_dir))
        tables, notes = self.tables(biz_dir, rulebook)
        return Biz(tables, asof, notes, biz_id)
