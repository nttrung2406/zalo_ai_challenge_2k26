"""Where does the pipeline lose points? Report for one or more eval runs (scripts/eval_gpu.sh output folders).

  python3 scripts/eval_report.py eval_runs/<label> [eval_runs/<other> ...]

Per run: PA, and every wrong / abstained answer attributed to a stage:
  loader-failed   the business's loader failed: all its questions abstained
  no-program      the LLM returned no program for the question
  program-error   the final program raised an error (abstained)
  unanswerable    answered unanswerable (wrong if the reference has a value, and vice versa)
  wrong-type      answer type differs from the reference
  wrong-value     right type, wrong value
plus how each business's loader was obtained (library as is / library repaired / generated) and timing. With two or
more runs, also a per-question diff of the first two.
"""
import json
import os
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.domain.scoring import score_one  # noqa: E402


def load(run):
    data, out = os.path.join(run, "data"), os.path.join(run, "out")
    qs = [json.loads(l) for l in open(os.path.join(data, "questions.jsonl")) if l.strip()]
    refs = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(data, "answers.jsonl")) if l.strip()}
    sub_p = os.path.join(out, "submission.jsonl")
    subs = {json.loads(l)["id"]: json.loads(l) for l in open(sub_p) if l.strip()} if os.path.exists(sub_p) else {}
    logs = {}
    for q in qs:
        p = os.path.join(out, "logs", f"{q['id']}.json")
        if os.path.exists(p):
            with open(p) as f:
                logs[q["id"]] = json.load(f)
    text = ""
    for f in ("run.log", "workers.log"):
        p = os.path.join(out, f)
        if os.path.exists(p):
            text += open(p, errors="replace").read()
    return qs, refs, subs, logs, text


def stage(q, ref, sub, log, loader_failed):
    if score_one(ref, sub) == 1:
        return "correct"
    t = (sub or {}).get("type", "abstain")
    if t == "abstain":
        if q["business_id"] in loader_failed:
            return "loader-failed"
        if not log or not log.get("code"):
            return "no-program"
        return "program-error"
    if t == "unanswerable" or ref.get("type") == "unanswerable":
        return "unanswerable"
    return "wrong-type" if t != ref.get("type") else "wrong-value"


def report(run):
    qs, refs, subs, logs, text = load(run)
    loader_failed = set(re.findall(r"\[(\S+)\] LOADER FAILED", text))
    lib_ok = set(re.findall(r"\[(\S+)\] using a library loader as is", text))
    lib_tried = set(re.findall(r"\[(\S+)\] library \S+ sim=", text))
    load_s = {b: float(s) for b, s in re.findall(r"\[(\S+)\] loaded in ([\d.]+)s", text)}
    per_biz, stages = defaultdict(Counter), Counter()
    rows = {}
    for q in qs:
        st = stage(q, refs[q["id"]], subs.get(q["id"]), logs.get(q["id"]), loader_failed)
        stages[st] += 1
        per_biz[q["business_id"]][st] += 1
        rows[q["id"]] = st
    n = len(qs)
    c = stages["correct"]
    abst = sum(v for k, v in stages.items() if k in ("loader-failed", "no-program", "program-error"))
    pa = (c - (n - c - abst)) / n if n else 0
    el = [l.get("elapsed_ms", 0) for l in logs.values()]
    total = re.findall(r"done in (\d+) s", text)
    print(f"\n=== {run}: PA {pa:.3f}  ({c} correct, {n - c - abst} wrong, {abst} abstain of {n})")
    print("    lost by stage: " + ", ".join(f"{k}={v}" for k, v in stages.most_common() if k != "correct"))
    if total:
        t = int(total[-1])
        print(f"    wall {t} s for {n} questions -> projected {t / max(n, 1) * 500 / 3600:.1f} h per 500 "
              f"(limit 6 h; businesses run in parallel, so this is rough)")
    if el:
        print(f"    elapsed_ms per question: median {sorted(el)[len(el) // 2]}")
    print(f"    {'business':10s} {'loader':16s} {'load_s':>7s}  PA     lost")
    for b in sorted(per_biz):
        k = per_biz[b]
        nb = sum(k.values())
        ab = k["loader-failed"] + k["no-program"] + k["program-error"]
        pab = (k["correct"] - (nb - k["correct"] - ab)) / nb
        src = ("FAILED" if b in loader_failed else "library" if b in lib_ok else
               "library-repair" if b in lib_tried else "generated")
        lost = ", ".join(f"{s}={v}" for s, v in k.items() if s != "correct")
        print(f"    {b:10s} {src:16s} {load_s.get(b, 0):7.0f}  {pab:+.2f}  {lost}")
    return rows


def main():
    runs = sys.argv[1:]
    if not runs:
        sys.exit(__doc__)
    results = [report(r) for r in runs]
    if len(results) >= 2:
        a, b = results[0], results[1]
        common = set(a) & set(b)
        better = [i for i in common if a[i] != "correct" and b[i] == "correct"]
        worse = [i for i in common if a[i] == "correct" and b[i] != "correct"]
        print(f"\n=== {runs[1]} vs {runs[0]}: {len(better)} questions fixed, {len(worse)} broken")
        for i in sorted(worse)[:20]:
            print(f"    broken: {i} ({b[i]})")


if __name__ == "__main__":
    main()
