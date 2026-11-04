"""Few-shot examples: retrieve verified (question, code) pairs by IDF-weighted word overlap; build the bank."""
import math
import re
from collections import Counter

from ..domain.parsing import norm_key


class ExampleRetriever:
    def __init__(self, items):
        self.items = list(items)
        self.toks = [self._tok(e["question"]) for e in self.items]
        df = Counter(t for ts in self.toks for t in set(ts))
        n = max(1, len(self.items))
        self.idf = {t: math.log(n / c) + 1 for t, c in df.items()}

    @staticmethod
    def _tok(s):
        s = re.sub(r"\d+", "#", norm_key(s))
        w = s.split()
        return set(w) | {a + "_" + b for a, b in zip(w, w[1:])}

    def get(self, qs, exclude_biz=None, k_per_q=2, k_total=8):
        """Examples for a batch of questions, never from `exclude_biz` (avoid leakage when evaluating on train)."""
        seen, out = set(), []
        for q in qs:
            qt = self._tok(q["question"])
            scored = []
            for i, (e, et) in enumerate(zip(self.items, self.toks)):
                if exclude_biz and e.get("business_id") == exclude_biz:
                    continue
                inter = qt & et
                if inter:
                    scored.append((sum(self.idf.get(t, 1) for t in inter) / (1 + 0.1 * len(qt ^ et)), i))
            for _, i in sorted(scored, reverse=True)[:k_per_q]:
                if i not in seen:
                    seen.add(i)
                    out.append(self.items[i])
        return out[:k_total]


def verified_examples(log_entries):
    """Keep scored-correct (question, code) pairs from per-question run logs."""
    items, seen = [], set()
    for e in log_entries:
        if e.get("score") == 1 and e.get("code") and e["id"] not in seen:
            seen.add(e["id"])
            items.append({"id": e["id"], "business_id": e["business_id"], "question": e["question"],
                          "as_of_date": e["as_of_date"], "code": e["code"], "type": e["final"]["type"]})
    return items
