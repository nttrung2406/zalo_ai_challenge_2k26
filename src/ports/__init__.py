"""Ports: the interfaces the application layer depends on. Adapters implement them."""
from typing import Any, Callable, Iterable, Protocol

import pandas as pd

Tables = dict[str, pd.DataFrame]
Message = dict[str, str]  # {"role": "user"|"model", "text": ...}


class LLMPort(Protocol):
    models: list[str]

    def generate(self, prompt: str | list[Message], system: str | None = None, temperature: float = 0.2,
                 models: list[str] | None = None, tag: str = "", json_mode: bool = False) -> tuple[str, str]:
        """Return (text, model_used)."""


class RawDataPort(Protocol):
    def load_raw(self, biz_dir: str) -> Tables:
        """Every sheet/file/table of a business as a raw frame (header=None; SQLite keeps its columns)."""

    def readme(self, biz_dir: str) -> str: ...


class LoaderRepository(Protocol):
    """Stores generated loader code, generation reports, and the canonical tables a loader produced."""

    def get_code(self, biz_id: str) -> str | None: ...

    def save_code(self, biz_id: str, code: str) -> str: ...

    def save_report(self, biz_id: str, name: str, text: str) -> None: ...

    def get_tables(self, biz_id: str, code: str) -> tuple[Tables, str] | None: ...

    def save_tables(self, biz_id: str, code: str, tables: Tables, notes: str) -> None: ...


class LoaderLibrary(Protocol):
    """Reviewed loaders of TRAIN businesses, reused for new businesses with the same file layout."""

    def entries(self) -> list[dict]:
        """[{"name": biz_id, "code": loader source, "signature": {"stems": [...], "headers": [...]}}]"""

    def add(self, name: str, code: str, signature: dict) -> None: ...


class LoaderRunner(Protocol):
    def run(self, code: str, raw: Tables) -> tuple[Tables, str]:
        """Execute a loader module's load(raw); return (tables, NOTES)."""


class CodeSandbox(Protocol):
    def run(self, B: Any, code: str, asof: str, timeout: float = 60, env: dict | None = None) -> dict:
        """Run one answer program with optional extra globals `env` (e.g. RAW, README).
        Returns {"result": record} or {"error": message}, plus "sec" and optionally "stdout"."""


class SplitRepository(Protocol):
    """A test/train split: rulebook, calendar, questions, business folders, optional reference answers."""

    def rulebook(self) -> str: ...

    def calendar(self) -> pd.DataFrame: ...

    def questions(self) -> list[dict]: ...

    def answers(self) -> dict[str, dict]: ...

    def business_dir(self, biz_id: str) -> str: ...


class ResultSink(Protocol):
    def done_ids(self) -> set[str]: ...

    def write(self, question: dict, record: dict, code: str | None, history: list, elapsed: float,
              ref: dict | None = None, score: int | None = None) -> None: ...

    def records(self) -> list[dict]: ...

    def log(self, message: str) -> None: ...


class ExampleRepository(Protocol):
    def items(self) -> list[dict]: ...

    def save(self, items: Iterable[dict]) -> None: ...


Logger = Callable[[str], None]
