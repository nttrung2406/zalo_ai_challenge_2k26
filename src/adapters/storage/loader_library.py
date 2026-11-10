"""LoaderLibrary adapter: train loaders as <dir>/<name>.py plus <dir>/index.json (name -> raw signature)."""
import json
import os


class FileLoaderLibrary:
    def __init__(self, path):
        self.path = path
        self._entries = None

    def _index_path(self):
        return os.path.join(self.path, "index.json")

    def entries(self):
        if self._entries is None:
            idx = {}
            if os.path.exists(self._index_path()):
                with open(self._index_path(), encoding="utf-8") as f:
                    idx = json.load(f)
            self._entries = []
            for name, sig in sorted(idx.items()):
                p = os.path.join(self.path, f"{name}.py")
                if os.path.exists(p):
                    with open(p, encoding="utf-8") as f:
                        self._entries.append({"name": name, "code": f.read(), "signature": sig})
        return self._entries

    def add(self, name, code, signature):
        os.makedirs(self.path, exist_ok=True)
        with open(os.path.join(self.path, f"{name}.py"), "w", encoding="utf-8") as f:
            f.write(code)
        idx = {}
        if os.path.exists(self._index_path()):
            with open(self._index_path(), encoding="utf-8") as f:
                idx = json.load(f)
        idx[name] = signature
        with open(self._index_path(), "w", encoding="utf-8") as f:
            json.dump(idx, f, ensure_ascii=False, indent=1, sort_keys=True)
        self._entries = None
