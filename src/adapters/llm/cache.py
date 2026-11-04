"""On-disk response cache decorating any LLMPort (keyed by preferred model, system, prompt, temperature, tag)."""
import hashlib
import json
import os


class CachedLLM:
    def __init__(self, inner, cache_dir, enabled=True):
        self.inner = inner
        self.cache_dir = cache_dir
        self.enabled = enabled
        os.makedirs(cache_dir, exist_ok=True)

    @property
    def models(self):
        return self.inner.models

    @staticmethod
    def _key(model_pref, system, prompt, temperature, tag):
        h = json.dumps([model_pref, system, prompt, temperature, tag], ensure_ascii=False).encode()
        return hashlib.sha256(h).hexdigest()[:32]

    def generate(self, prompt, system=None, temperature=0.2, models=None, tag="", json_mode=False):
        k = self._key((models or self.inner.models)[0], system, prompt, temperature, tag)
        cp = os.path.join(self.cache_dir, k + ".json")
        if self.enabled and os.path.exists(cp):
            with open(cp, encoding="utf-8") as f:
                d = json.load(f)
            return d["text"], d["model"]
        text, model = self.inner.generate(prompt, system=system, temperature=temperature, models=models, tag=tag,
                                          json_mode=json_mode)
        if self.enabled:
            with open(cp, "w", encoding="utf-8") as f:
                json.dump({"model": model, "text": text}, f, ensure_ascii=False)
        return text, model
