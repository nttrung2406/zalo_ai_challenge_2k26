"""Local LLM adapter for LLMPort: an OpenAI-compatible server on this machine (vLLM, or llama.cpp's llama-server).

Selected by the container when DM_PROVIDER=local. Standard library only. The server holds one model, so `models` is
just its served name. The model's reasoning (vLLM / llama.cpp `reasoning_content`, or an inline <think>...</think>
block) is kept per thread and exposed with last_thinking(), so the pipeline can log it per question.

Sampling can be pinned for reproducible runs: `sampling` overrides the caller's temperature and adds top_p / top_k /
seed / ... to every request (e.g. Qwen3 thinking mode: temperature 0.6, top_p 0.95, top_k 20, fixed seed).
"""
import json
import re
import threading
import time
import urllib.error
import urllib.request

_THINK = re.compile(r"^\s*<think>(.*?)</think>\s*", re.S)


class OpenAICompatLLM:
    def __init__(self, base_url, model="local", usage_path=None, max_tokens=4096, request_timeout=3600,
                 max_wait=900, sampling=None, extra_body=None):
        self.base_url = base_url.rstrip("/")
        self.models = [model]
        self.usage_path = usage_path
        self.max_tokens = max_tokens
        self.request_timeout = request_timeout  # a long generation (thinking + code) can take many minutes
        self.max_wait = max_wait  # how long to keep retrying while the server is (re)starting
        self.sampling = dict(sampling or {})
        self.extra_body = dict(extra_body or {})
        self._lock = threading.Lock()
        self._tl = threading.local()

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

    def last_thinking(self):
        """Reasoning text of this thread's last generate() call (None when the model produced none)."""
        return getattr(self._tl, "thinking", None)

    @staticmethod
    def split_thinking(msg):
        content = msg.get("content") or ""
        thinking = msg.get("reasoning_content") or msg.get("reasoning")
        m = _THINK.match(content)
        if m:  # server without a reasoning parser: the model's <think> block is inline
            thinking = (thinking or "") + m.group(1)
            content = content[m.end():]
        return content, (thinking if thinking and thinking.strip() else None)

    def generate(self, prompt, system=None, temperature=0.2, models=None, tag="", json_mode=False):
        model = self.models[0]
        body = {"model": model, "messages": self._messages(prompt, system), "temperature": temperature,
                "max_tokens": self.max_tokens, **self.sampling, **self.extra_body}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        self._tl.thinking = None
        t0, attempt, last = time.time(), 0, None
        while time.time() - t0 < self.max_wait:
            try:
                ts = time.time()
                r = self._post(body)
                self._log_usage(model, tag, ts, r.get("usage") or {})
                text, self._tl.thinking = self.split_thinking(r["choices"][0]["message"])
                return text, model
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:500]
                if e.code == 400:  # e.g. prompt longer than the context window: retrying will not help
                    raise RuntimeError(f"LLM server rejected the request ({tag}): {detail}") from e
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
