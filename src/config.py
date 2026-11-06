"""Settings from environment / .env.

  api_token_gg_stu   Gemini API key
  DM_CACHE           cache directory (raw pickles, canonical tables, LLM responses, generated loaders)
  DM_MODELS          comma list overriding the model preference order
  DM_LLM_CACHE=0     disable the LLM response cache
  DM_VOTERS=N        N programs per question, each from the model list rotated by one (majority vote; default 1)
  DM_REVIEW_MODELS   comma list of models for the reviewer (default: DM_MODELS)
  ANTHROPIC_API_KEY  when set, Claude (AnthropicLLM) is used instead of Gemini
  DM_ANTHROPIC_MODELS  comma list of Claude models (default claude-opus-5-5)
  DM_PROVIDER        api (default: Gemini / Claude over the network) or local (llama.cpp llama-server)
  LOCAL_LLM_URL      OpenAI-compatible base URL of llama-server (default http://127.0.0.1:8080/v1)
  LOCAL_MODEL_ALIAS  model name reported by / sent to llama-server (default local)
  LOCAL_MAX_TOKENS   max tokens generated per call in local mode (default 4096)
"""
import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODELS = ["gemini-3.5-flash", "gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash",
                  "gemini-3-flash-preview", "gemini-flash-latest", "gemini-3.5-flash-lite"]


def _anthropic_models():
    return [m.strip() for m in os.environ.get("DM_ANTHROPIC_MODELS", "claude-opus-5-5").split(",") if m.strip()]


def _models():
    return [m.strip() for m in os.environ.get("DM_MODELS", ",".join(DEFAULT_MODELS)).split(",") if m.strip()]


@dataclass
class Settings:
    cache_dir: str = field(default_factory=lambda: os.environ.get("DM_CACHE", os.path.join(ROOT, ".cache")))
    models: list = field(default_factory=_models)
    api_key: str = field(default_factory=lambda: os.environ.get("api_token_gg_stu", ""))
    anthropic_key: str = field(default_factory=lambda: os.environ.get("ANTHROPIC_API_KEY", ""))
    anthropic_models: list = field(default_factory=_anthropic_models)
    llm_cache: bool = field(default_factory=lambda: os.environ.get("DM_LLM_CACHE", "1") != "0")
    voters: int = field(default_factory=lambda: int(os.environ.get("DM_VOTERS", "1")))
    review_models: list = field(default_factory=lambda: [m.strip() for m in os.environ.get("DM_REVIEW_MODELS", "")
                                                         .split(",") if m.strip()] or None)
    provider: str = field(default_factory=lambda: os.environ.get("DM_PROVIDER", "api").strip().lower() or "api")
    local_url: str = field(default_factory=lambda: os.environ.get("LOCAL_LLM_URL", "http://127.0.0.1:8080/v1"))
    local_model: str = field(default_factory=lambda: os.environ.get("LOCAL_MODEL_ALIAS", "local"))
    local_max_tokens: int = field(default_factory=lambda: int(os.environ.get("LOCAL_MAX_TOKENS", "4096")))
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
