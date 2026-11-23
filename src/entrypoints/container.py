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
            usage = os.path.join(self.s.llm_cache_dir, "usage.jsonl")
            if self.s.provider == "local":  # vLLM (predict.sh) or llama.cpp (src/local/run.sh) on this machine
                from ..adapters.llm.openai_compat import OpenAICompatLLM
                inner = OpenAICompatLLM(self.s.local_url, self.s.local_model, usage_path=usage,
                                        max_tokens=self.s.local_max_tokens, sampling=self.s.local_sampling,
                                        extra_body=self.s.local_extra_body)
            elif self.s.anthropic_key:  # preferred when an Anthropic key is configured
                from ..adapters.llm.anthropic_llm import AnthropicLLM
                inner = AnthropicLLM(self.s.anthropic_key, self.s.anthropic_models, usage_path=usage)
            else:
                inner = GeminiLLM(self.s.api_key, self.s.models, usage_path=usage)
            self._llm = CachedLLM(inner, self.s.llm_cache_dir, enabled=self.s.llm_cache)
        return self._llm

    def raw_source(self):
        return FileRawDataSource(self.s.cache_dir)

    def loader_repo(self):
        return FileLoaderRepository(self.s.loaders_dir, self.s.cache_dir, self.s.fixed_loaders_dir)

    def loader_generator(self, log=None):
        from ..application.loader_audit import LoaderAuditor
        from ..application.loader_generation import with_finalizer
        from ..application.loader_library import LoaderMatcher
        auditor = LoaderAuditor(self.llm, InProcessLoaderRunner(), log=log or self.log)
        matcher = LoaderMatcher(self.loader_library(), InProcessLoaderRunner(), log=log or self.log,
                                prepare=with_finalizer) if self.s.use_library else None
        return LoaderGenerationService(self.llm, self.raw_source(), self.loader_repo(), InProcessLoaderRunner(),
                                       log=log or self.log, auditor=auditor, matcher=matcher)

    def loader_library(self):
        from ..adapters.storage.loader_library import FileLoaderLibrary
        return FileLoaderLibrary(self.s.loader_library)

    def canonicalization(self, log=None):
        from ..application.freeform import BusinessClassifier, FreeformLoaderService
        log = log or self.log
        classifier = BusinessClassifier(self.llm, self.raw_source(), self.s.cache_dir, log=log)
        free = FreeformLoaderService(self.llm, self.raw_source(), self.s.loaders_dir, log=log)
        return CanonicalizationService(self.loader_generator(log), self.raw_source(), self.loader_repo(),
                                       InProcessLoaderRunner(), classifier=classifier, free_loader=free, log=log)

    def example_repo(self, path=None):
        return JsonlExampleRepository(path or self.s.example_bank)

    def run_split(self, split_dir, out_dir, bank_path=None, batch_size=8, max_fix=1, review=True):
        sink = JsonlResultSink(out_dir)
        ms = self.llm.models
        voters = [None] + [ms[n % len(ms):] + ms[:n % len(ms)] for n in range(1, self.s.voters)]
        qa = QuestionAnsweringService(self.llm, ForkSandbox(), log=sink.log, batch_size=batch_size, max_fix=max_fix,
                                      review=review, voters=voters, review_models=self.s.review_models)
        retriever = ExampleRetriever(self.example_repo(bank_path).items())
        return RunSplit(DirectorySplit(split_dir), self.canonicalization(sink.log), qa, sink, retriever,
                        raw_source=self.raw_source()), sink
