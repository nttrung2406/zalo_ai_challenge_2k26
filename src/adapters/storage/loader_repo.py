"""LoaderRepository adapter: loader code as .py files, reports as text, canonical tables as pickle.

Reviewed loaders committed in `fixed_dir` (src/loaders/<biz_id>.py) take precedence over generated ones.
"""
import hashlib
import os
import pickle

from ...domain import parsing, schema

# Canonical tables also depend on the deterministic post-processing every loader's output goes through, so a change
# there must invalidate the pickles too.
_FINALIZE_SIG = hashlib.md5(b"".join(open(m.__file__, "rb").read() for m in (schema, parsing))).hexdigest()


class FileLoaderRepository:
    def __init__(self, gen_dir, cache_dir, fixed_dir=None):
        self.gen_dir = gen_dir
        self.cache_dir = cache_dir
        self.fixed_dir = fixed_dir
        os.makedirs(gen_dir, exist_ok=True)

    def path(self, biz_id):
        if self.fixed_dir:
            fixed = os.path.join(self.fixed_dir, f"{biz_id}.py")
            if os.path.exists(fixed):
                return fixed
        return os.path.join(self.gen_dir, f"{biz_id}.py")

    def get_code(self, biz_id):
        p = self.path(biz_id)
        return open(p, encoding="utf-8").read() if os.path.exists(p) else None

    def save_code(self, biz_id, code):
        p = os.path.join(self.gen_dir, f"{biz_id}.py")
        with open(p, "w", encoding="utf-8") as f:
            f.write(code)
        return p

    def delete_code(self, biz_id):
        p = os.path.join(self.gen_dir, f"{biz_id}.py")
        if os.path.exists(p):
            os.remove(p)

    def save_report(self, biz_id, name, text):
        with open(os.path.join(self.gen_dir, f"{biz_id}.{name}.report.txt"), "w", encoding="utf-8") as f:
            f.write(text)

    def _tables_path(self, biz_id, code):
        h = hashlib.md5((code + _FINALIZE_SIG).encode()).hexdigest()[:10]
        return os.path.join(self.cache_dir, f"canon_{biz_id}_{h}.pkl")

    def get_tables(self, biz_id, code):
        p = self._tables_path(biz_id, code)
        if not os.path.exists(p):
            return None
        with open(p, "rb") as f:
            return pickle.load(f)

    def save_tables(self, biz_id, code, tables, notes):
        with open(self._tables_path(biz_id, code), "wb") as f:
            pickle.dump((tables, notes), f)
