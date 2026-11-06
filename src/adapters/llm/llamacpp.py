"""Local LLM adapter for LLMPort: a llama.cpp `llama-server` (OpenAI-compatible /v1/chat/completions).

Selected by the container when DM_PROVIDER=local. Standard library only, so the local mode needs no SDK.
Started and stopped by src/local/run.sh; the server holds one GGUF model, so `models` is just its alias.
"""
import json
import threading
import time
import urllib.error
import urllib.request


class LlamaCppLLM:
    def __init__(self, base_url, model="local", usage_path=None, max_tokens=4096, request_timeout=1800,
                 max_wait=900):
        self.base_url = base_url.rstrip("/")
        self.models = [model]
        self.usage_path = usage_path
        self.max_tokens = max_tokens
        self.request_timeout = request_timeout  # CPU inference of a long prompt can take many minutes
        self.max_wait = max_wait  # how long to keep retrying while the server is (re)starting
        self._lock = threading.Lock()

    @staticmethod
    def _messages(prompt, system):
        msgs = [{"role": "system", "content": system}] if system else []
        if not isinstance(prompt, list):
            return msgs + [{"role": "user", "content": prompt}]
        return msgs + [{"role": "assistant" if m["role"] == "model" else "user", "content": m["text"]} for m in prompt]

    def _post(self, body):
        req = urllib.request.Request(self.base_url + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.request_timeout) as r:
            return json.loads(r.read())

    def generate(self, prompt, system=None, temperature=0.2, models=None, tag="", json_mode=False):
        model = self.models[0]
        body = {"model": model, "messages": self._messages(prompt, system), "temperature": temperature,
                "max_tokens": self.max_tokens}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        t0, attempt, last = time.time(), 0, None
        while time.time() - t0 < self.max_wait:
            try:
                ts = time.time()
                r = self._post(body)
                self._log_usage(model, tag, ts, r.get("usage") or {})
                return r["choices"][0]["message"].get("content") or "", model
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:500]
                if e.code == 400:  # e.g. prompt longer than the context window: retrying will not help
                    raise RuntimeError(f"llama-server rejected the request ({tag}): {detail}") from e
                last = f"HTTP {e.code}: {detail}"
            except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
                last = e
            attempt += 1
            time.sleep(min(30, 2 * attempt))
        raise RuntimeError(f"local LLM unavailable after {self.max_wait}s at {self.base_url}: {last}")

    def _log_usage(self, model, tag, ts, u):
        if not self.usage_path:
            return
        rec = {"t": ts, "model": model, "tag": tag, "sec": round(time.time() - ts, 1),
               "in": u.get("prompt_tokens"), "out": u.get("completion_tokens")}
        with self._lock, open(self.usage_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
