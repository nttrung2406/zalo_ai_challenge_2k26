"""ExampleRepository adapter: verified (question, code) pairs in a JSONL file."""
import os

from .jsonl import load_jsonl, write_jsonl


class JsonlExampleRepository:
    def __init__(self, path):
        self.path = path

    def items(self):
        return load_jsonl(self.path) if self.path and os.path.exists(self.path) else []

    def save(self, items):
        write_jsonl(self.path, items)
