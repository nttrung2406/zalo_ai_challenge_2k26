"""Settings from environment / .env.

  api_token_gg_stu   Gemini API key
  DM_CACHE           cache directory (raw pickles, canonical tables, LLM responses, generated loaders)
  DM_MODELS          comma list overriding the model preference order
  DM_LLM_CACHE=0     disable the LLM response cache
  DM_VOTERS=N        N programs per question, each from the model list rotated by one (majority vote; default 1)
  DM_REVIEW_MODELS   comma list of models for the reviewer (default: DM_MODELS)
  ANTHROPIC_API_KEY  when set, Claude (AnthropicLLM) is used instead of Gemini
  DM_ANTHROPIC_MODELS  comma list of Claude models (default claude-opus-5-5)
  DM_PROVIDER        api (default: Gemini / Claude over the network) or local (vLLM / llama.cpp on this machine)
  LOCAL_LLM_URL      OpenAI-compatible base URL of the local server (default http://127.0.0.1:8080/v1)
  LOCAL_MODEL_ALIAS  model name served by the local server (default local)
  LOCAL_MAX_TOKENS   max tokens generated per call in local mode (default 4096)
  LOCAL_TEMPERATURE, LOCAL_TOP_P, LOCAL_TOP_K, LOCAL_MIN_P, LOCAL_SEED
                     when set, pin these sampling settings on every local call (reproducible runs)
  DM_LOADER_LIBRARY  folder of reusable train loaders (default src/loader_library); DM_LIBRARY=0 disables reuse
  LOCAL_ENABLE_THINKING  1/0: pass chat_template_kwargs.enable_thinking (Qwen3 thinking mode); unset = model default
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


def _local_sampling():
    out = {}
    for env, key, cast in (("LOCAL_TEMPERATURE", "temperature", float), ("LOCAL_TOP_P", "top_p", float),
                           ("LOCAL_TOP_K", "top_k", int), ("LOCAL_MIN_P", "min_p", float), ("LOCAL_SEED", "seed", int)):
        v = os.environ.get(env, "").strip()
        if v:
            out[key] = cast(v)
    return out


def _local_extra_body():
    v = os.environ.get("LOCAL_ENABLE_THINKING", "").strip()
    return {"chat_template_kwargs": {"enable_thinking": v not in ("0", "false", "no")}} if v else {}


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
    local_sampling: dict = field(default_factory=lambda: _local_sampling())
    local_extra_body: dict = field(default_factory=lambda: _local_extra_body())
    example_bank: str = os.path.join(ROOT, "src", "example_bank.jsonl")
    fixed_loaders_dir: str = os.path.join(ROOT, "src", "loaders")
    loader_library: str = field(default_factory=lambda: os.environ.get(
        "DM_LOADER_LIBRARY", os.path.join(ROOT, "src", "loader_library")))
    use_library: bool = field(default_factory=lambda: os.environ.get("DM_LIBRARY", "1") != "0")

    @property
    def llm_cache_dir(self):
        return os.path.join(self.cache_dir, "llm")

    @property
    def loaders_dir(self):
        return os.path.join(self.cache_dir, "loaders")


def load_settings():
    load_dotenv(os.path.join(ROOT, ".env"))
    return Settings()
