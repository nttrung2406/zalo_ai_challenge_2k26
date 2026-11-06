"""Claude adapter for LLMPort (anthropic SDK): model fallback, backoff on 429/5xx/overloaded, usage log.

Selected by the container when ANTHROPIC_API_KEY is set. The SDK is imported lazily so it stays optional.
Current Claude models reject sampling parameters, so `temperature` is accepted for LLMPort compatibility but not
sent; thinking is left at the model default (adaptive) and depth is set with output_config.effort.
"""
import json
import threading
import time


class AnthropicLLM:
    def __init__(self, api_key, models, usage_path=None, max_wait=900, max_tokens=16000, effort="medium", client=None):
        self.api_key = api_key
        self.models = list(models)
        self.usage_path = usage_path
        self.max_wait = max_wait
        self.max_tokens = max_tokens
        self.effort = effort
        self._client = client
        self._lock = threading.Lock()

    def client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic(api_key=self.api_key)
        return self._client

    @staticmethod
    def _messages(prompt):
        if not isinstance(prompt, list):
            return [{"role": "user", "content": prompt}]
        return [{"role": "assistant" if m["role"] == "model" else "user", "content": m["text"]} for m in prompt]

    def generate(self, prompt, system=None, temperature=0.2, models=None, tag="", json_mode=False):
        models = models or self.models
        kw = dict(max_tokens=self.max_tokens, messages=self._messages(prompt), output_config={"effort": self.effort})
        if system:
            kw["system"] = system
        t0, attempt, last = time.time(), 0, None
        while time.time() - t0 < self.max_wait:
            for m in models:
                try:
                    ts = time.time()
                    r = self.client().messages.create(model=m, **kw)
                    text = "".join(getattr(b, "text", "") for b in r.content if getattr(b, "type", "") == "text")
                    self._log_usage(m, tag, ts, getattr(r, "usage", None))
                    return text, m
                except Exception as e:  # noqa: BLE001
                    last = e
                    msg = str(e)
                    if any(k in msg for k in ("401", "403", "authentication", "permission")):
                        raise
            attempt += 1
            time.sleep(min(60, 5 * attempt))
        raise RuntimeError(f"LLM unavailable after {self.max_wait}s: {last}")

    def _log_usage(self, model, tag, ts, um):
        if not self.usage_path:
            return
        rec = {"t": ts, "model": model, "tag": tag, "sec": round(time.time() - ts, 1),
               "in": getattr(um, "input_tokens", None), "out": getattr(um, "output_tokens", None)}
        with self._lock, open(self.usage_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
