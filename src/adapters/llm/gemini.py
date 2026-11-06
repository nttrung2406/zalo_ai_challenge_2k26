"""Gemini adapter for LLMPort: model fallback, backoff on 503/429, per-model cool-down, usage log."""
import json
import re
import threading
import time


def _retry_seconds(msg, default):
    m = re.search(r"retry in (?:(\d+)h)?(?:(\d+)m)?([\d.]+)s", msg)
    if m:
        return int(m.group(1) or 0) * 3600 + int(m.group(2) or 0) * 60 + float(m.group(3))
    return default


class GeminiLLM:
    def __init__(self, api_key, models, usage_path=None, max_wait=900, request_timeout=300):
        self.api_key = api_key
        self.models = list(models)
        self.usage_path = usage_path
        self.max_wait = max_wait
        self.request_timeout = request_timeout  # seconds; a dropped connection otherwise hangs the run forever
        self._client = None
        self._cooldown = {}  # model -> unix time until which it is skipped
        self._lock = threading.Lock()

    def client(self):
        if self._client is None:
            from google import genai
            from google.genai import types
            self._client = genai.Client(api_key=self.api_key,
                                        http_options=types.HttpOptions(timeout=int(self.request_timeout * 1000)))
        return self._client

    def _config(self, system, temperature, json_mode):
        from google.genai import types
        cfg = dict(temperature=temperature)
        if system:
            cfg["system_instruction"] = system
        if json_mode:
            cfg["response_mime_type"] = "application/json"
        return types.GenerateContentConfig(**cfg)

    @staticmethod
    def _contents(prompt):
        if not isinstance(prompt, list):
            return prompt
        from google.genai import types
        return [types.Content(role=m["role"], parts=[types.Part(text=m["text"])]) for m in prompt]

    def generate(self, prompt, system=None, temperature=0.2, models=None, tag="", json_mode=False):
        models = models or self.models
        cfg = self._config(system, temperature, json_mode)
        contents = self._contents(prompt)
        t0, attempt, last = time.time(), 0, None
        while time.time() - t0 < self.max_wait:
            now = time.time()
            avail = [m for m in models if self._cooldown.get(m, 0) <= now]
            if not avail:
                time.sleep(min(30, max(1, min(self._cooldown[m] for m in models) - now)))
                continue
            for m in avail:
                try:
                    ts = time.time()
                    r = self.client().models.generate_content(model=m, contents=contents, config=cfg)
                    self._log_usage(m, tag, ts, getattr(r, "usage_metadata", None))
                    return r.text or "", m
                except Exception as e:  # noqa: BLE001
                    last = e
                    self._cool_down(m, str(e), attempt)
            attempt += 1
        raise RuntimeError(f"LLM unavailable after {self.max_wait}s: {last}")

    def _cool_down(self, m, msg, attempt):
        if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
            per_day = "per day" in msg and "per minute" not in msg
            self._cooldown[m] = time.time() + (6 * 3600 if per_day else _retry_seconds(msg, 60))
        elif any(k in msg for k in ("503", "UNAVAILABLE", "500", "INTERNAL", "overloaded")):
            self._cooldown[m] = time.time() + min(60, 5 * (attempt + 1))
        elif "404" in msg or "NOT_FOUND" in msg or ("400" in msg and "model" in msg.lower()):
            self._cooldown[m] = time.time() + 86400
        else:
            self._cooldown[m] = time.time() + 10

    def _log_usage(self, model, tag, ts, um):
        if not self.usage_path:
            return
        rec = {"t": ts, "model": model, "tag": tag, "sec": round(time.time() - ts, 1),
               "in": getattr(um, "prompt_token_count", None), "out": getattr(um, "candidates_token_count", None)}
        with self._lock, open(self.usage_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
