"""Settings from environment / .env.

  api_token_gg_stu   Gemini API key
  DM_CACHE           cache directory (raw pickles, canonical tables, LLM responses, generated loaders)
  DM_MODELS          comma list overriding the model preference order
  DM_LLM_CACHE=0     disable the LLM response cache
"""
import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODELS = ["gemini-3.5-flash", "gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash",
                  "gemini-3-flash-preview", "gemini-flash-latest", "gemini-3.5-flash-lite"]


def _models():
    return [m.strip() for m in os.environ.get("DM_MODELS", ",".join(DEFAULT_MODELS)).split(",") if m.strip()]


@dataclass
class Settings:
    cache_dir: str = field(default_factory=lambda: os.environ.get("DM_CACHE", os.path.join(ROOT, ".cache")))
    models: list = field(default_factory=_models)
    api_key: str = field(default_factory=lambda: os.environ.get("api_token_gg_stu", ""))
    llm_cache: bool = field(default_factory=lambda: os.environ.get("DM_LLM_CACHE", "1") != "0")
    example_bank: str = os.path.join(ROOT, "src", "example_bank.jsonl")
    fixed_loaders_dir: str = os.path.join(ROOT, "src", "loaders")

    @property
    def llm_cache_dir(self):
        return os.path.join(self.cache_dir, "llm")

    @property
    def loaders_dir(self):
        return os.path.join(self.cache_dir, "loaders")


def load_settings():
    load_dotenv(os.path.join(ROOT, ".env"))
    return Settings()
