"""Composition root: wires adapters into the application services."""
import os

from ..adapters.llm.cache import CachedLLM
from ..adapters.llm.gemini import GeminiLLM
from ..adapters.output.jsonl_sink import JsonlResultSink
from ..adapters.sandbox.fork_sandbox import ForkSandbox
from ..adapters.sandbox.loader_runner import InProcessLoaderRunner
from ..adapters.storage.example_bank import JsonlExampleRepository
from ..adapters.storage.loader_repo import FileLoaderRepository
from ..adapters.storage.raw_files import FileRawDataSource
from ..adapters.storage.split_dir import DirectorySplit
from ..application.canonicalization import CanonicalizationService
from ..application.examples import ExampleRetriever
from ..application.loader_generation import LoaderGenerationService
from ..application.pipeline import RunSplit
from ..application.question_answering import QuestionAnsweringService
from ..config import load_settings


class Container:
    def __init__(self, settings=None, log=print):
        self.s = settings or load_settings()
        self.log = log
        os.makedirs(self.s.llm_cache_dir, exist_ok=True)
        self._llm = None

    @property
    def llm(self):
        if self._llm is None:
            gem = GeminiLLM(self.s.api_key, self.s.models, usage_path=os.path.join(self.s.llm_cache_dir, "usage.jsonl"))
            self._llm = CachedLLM(gem, self.s.llm_cache_dir, enabled=self.s.llm_cache)
        return self._llm

    def raw_source(self):
        return FileRawDataSource(self.s.cache_dir)

    def loader_repo(self):
        return FileLoaderRepository(self.s.loaders_dir, self.s.cache_dir, self.s.fixed_loaders_dir)

    def loader_generator(self, log=None):
        return LoaderGenerationService(self.llm, self.raw_source(), self.loader_repo(), InProcessLoaderRunner(),
                                       log=log or self.log)

    def canonicalization(self, log=None):
        return CanonicalizationService(self.loader_generator(log), self.raw_source(), self.loader_repo(),
                                       InProcessLoaderRunner())

    def example_repo(self, path=None):
        return JsonlExampleRepository(path or self.s.example_bank)

    def run_split(self, split_dir, out_dir, bank_path=None, batch_size=8, max_fix=1):
        sink = JsonlResultSink(out_dir)
        qa = QuestionAnsweringService(self.llm, ForkSandbox(), log=sink.log, batch_size=batch_size, max_fix=max_fix)
        retriever = ExampleRetriever(self.example_repo(bank_path).items())
        return RunSplit(DirectorySplit(split_dir), self.canonicalization(sink.log), qa, sink, retriever), sink
