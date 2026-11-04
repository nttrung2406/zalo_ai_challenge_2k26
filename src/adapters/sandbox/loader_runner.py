"""LoaderRunner adapter: executes a generated loader module in-process with the loader helper namespace."""
from ...domain.raw_tables import loader_namespace


class InProcessLoaderRunner:
    def run(self, code, raw):
        ns = loader_namespace()
        exec(compile(code, "<loader>", "exec"), ns)
        tables = ns["load"](raw)
        return tables, ns.get("NOTES", "")
