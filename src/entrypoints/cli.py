"""Command line interface.

python -m src run --split train --out runs/x [--biz biz_111,biz_115] [--limit 20] [--bank f.jsonl] [--finalize]
python -m src run --split /data --out /result --finalize          # inference (Docker)
python -m src gen-loader train/data/biz_111 [...] [--force]
python -m src build-bank runs/x [runs/y ...] [--bank f.jsonl]
python -m src bank-from-codes --split public_test --answers runs/claude/submission.jsonl runs/claude/codes/*.json
python -m src score train/answers.jsonl runs/x/submission.jsonl [--questions q.jsonl]
python -m src merge --split public_test --out runs/pub runs/pub/parts/*   # merge per-business runs
python -m src replay --split public_test --out runs/pub_v2 runs/pub/parts/*   # re-run logged code, no LLM
python -m src context --split public_test --biz <biz>            # what the answering LLM sees
python -m src exec-codes --split public_test --out runs/x/<biz>   codes.json   # run {qid: code} answers
python -m src profile train/data/biz_111
python -m src devcheck biz_111 [...]                              # LLM-free check of loaders + rules (train)
"""
import argparse
import json
import os
import sys

from ..config import ROOT


def _split_path(p):
    return p if os.path.isdir(p) else os.path.join(ROOT, p)


def cmd_run(a):
    from .container import Container
    c = Container()
    run, sink = c.run_split(_split_path(a.split), a.out, a.bank, a.batch, a.max_fix, review=not a.no_review)
    run(set(a.biz.split(",")) if a.biz else None, a.limit)
    calls = dict(run.qa.calls)
    n = len(sink.records())
    sink.log(f"LLM calls this run (cached ones included): {calls} total={sum(calls.values())}; answers on file={n}")
    if a.finalize:
        from ..adapters.storage.split_dir import DirectorySplit
        ids = [q["id"] for q in DirectorySplit(_split_path(a.split)).questions()]
        sink.finalize(ids)
        sink.log(f"wrote {len(ids)} answers to {sink.sub_path}")


def cmd_finalize(a):
    """Rewrite <out>/submission.jsonl in question order, one line per question (missing -> abstain). Used after several
    `run --biz ...` worker processes appended to the same output directory."""
    from ..adapters.output.jsonl_sink import JsonlResultSink
    from ..adapters.storage.split_dir import DirectorySplit
    sink = JsonlResultSink(a.out, echo=False)
    ids = [q["id"] for q in DirectorySplit(_split_path(a.split)).questions()]
    have = {r["id"] for r in sink.records()}
    sink.finalize(ids)
    sink.log(f"finalize: {len(ids)} questions, {len(have & set(ids))} answered, rest abstain -> {sink.sub_path}")


def cmd_build_library(a):
    """Copy the loaders of a split WITH reference answers (train) into the reusable loader library."""
    from ..adapters.storage.split_dir import DirectorySplit
    from ..application.loader_generation import strip_finalizer
    from ..application.column_align import raw_profiles
    from ..application.loader_library import raw_signature
    from .container import Container
    split = DirectorySplit(_split_path(a.split))
    if not split.answers():
        raise SystemExit("build-library only takes a split with answers.jsonl (train): test data must not be reused")
    c = Container()
    lib, repo = c.loader_library(), c.loader_repo()
    for biz in sorted({q["business_id"] for q in split.questions()}):
        code = repo.get_code(biz)
        if not code:
            print(f"{biz}: no loader, skipped")
            continue
        raw = c.raw_source().load_raw(split.business_dir(biz))
        lib.add(biz, strip_finalizer(code), {**raw_signature(raw), "tables": raw_profiles(raw)})
        print(f"{biz}: added")


def cmd_gen_loader(a):
    from ..adapters.storage.split_dir import DirectorySplit
    from .container import Container
    c = Container()
    for d in a.biz_dirs:
        split = DirectorySplit(os.path.dirname(os.path.dirname(os.path.normpath(d))))
        c.loader_generator().ensure(d, split.rulebook(), force=a.force)
        print(c.loader_repo().path(os.path.basename(os.path.normpath(d))))


def cmd_build_bank(a):
    from ..adapters.output.jsonl_sink import read_run_logs
    from ..application.examples import verified_examples
    from .container import Container
    items = verified_examples(e for d in a.run_dirs for e in read_run_logs(d))
    Container().example_repo(a.bank).save(items)
    print(f"{len(items)} examples")


def cmd_bank_from_codes(a):
    """Example bank from hand-written {qid: code} files: keep portable programs that reproduce the reference answer."""
    from ..adapters.sandbox.fork_sandbox import ForkSandbox
    from ..adapters.storage.jsonl import load_jsonl
    from ..adapters.storage.split_dir import DirectorySplit
    from ..application.examples import bank_candidates
    from ..domain.periods import set_calendar
    from ..domain.scoring import score_one
    from .container import Container
    split = DirectorySplit(_split_path(a.split))
    set_calendar(split.calendar())
    from ..domain.business import set_counted_statuses
    set_counted_statuses(split.rulebook())
    qs = {q["id"]: q for q in split.questions()}
    refs = {r["id"]: r for r in load_jsonl(a.answers)}
    codes = {}
    for f in a.code_files:
        codes.update(json.load(open(f, encoding="utf-8")))
    cands = bank_candidates(codes, qs, refs)
    print(f"{len(codes)} programs -> {len(cands)} portable candidates")
    keep = cands
    if not a.no_verify:
        c, sb, keep = Container(), ForkSandbox(), []
        canon = c.canonicalization(lambda m: None)
        by_biz = {}
        for e in cands:
            by_biz.setdefault(e["business_id"], []).append(e)
        for biz, es in sorted(by_biz.items()):
            try:
                B = canon.business(split.business_dir(biz), es[0]["as_of_date"], split.rulebook())
            except Exception as ex:  # noqa: BLE001
                print(f"[{biz}] cannot load: {ex!r}")
                continue
            ok = 0
            for e in es:
                res = sb.run(B, e["code"], e["as_of_date"])
                if "result" in res and score_one(refs[e["id"]], {"id": e["id"], **res["result"]}) == 1:
                    keep.append(e)
                    ok += 1
            print(f"[{biz}] {ok}/{len(es)} verified")
    c = Container()
    c.example_repo(a.bank).save(keep)
    print(f"{len(keep)} examples -> {a.bank or c.s.example_bank}")


def cmd_score(a):
    from ..adapters.storage.jsonl import load_jsonl
    from ..domain.scoring import evaluate
    refs, subs = load_jsonl(a.answers), load_jsonl(a.submission)
    qs = load_jsonl(a.questions) if a.questions else None
    if qs:
        ids = {q["id"] for q in qs}
        refs = [r for r in refs if r["id"] in ids]
    out, _ = evaluate(refs, subs, qs)
    print(json.dumps(out, ensure_ascii=False, indent=1))


def cmd_merge(a):
    import shutil

    from ..adapters.output.jsonl_sink import JsonlResultSink
    from ..adapters.storage.jsonl import load_jsonl
    from ..adapters.storage.split_dir import DirectorySplit
    sink = JsonlResultSink(a.out, echo=False)
    records = {}
    for d in a.parts:
        p = os.path.join(d, "submission.jsonl")
        if os.path.exists(p):
            records.update({r["id"]: r for r in load_jsonl(p)})
        logs = os.path.join(d, "logs")
        if os.path.isdir(logs):
            for fn in os.listdir(logs):
                shutil.copy(os.path.join(logs, fn), os.path.join(a.out, "logs", fn))
    ids = [q["id"] for q in DirectorySplit(_split_path(a.split)).questions()]
    with open(sink.sub_path, "w", encoding="utf-8") as f:
        for i in ids:
            f.write(json.dumps(records.get(i, {"id": i, "type": "abstain"}), ensure_ascii=False) + "\n")
    print(f"merged {len(records)} answers from {len(a.parts)} parts; wrote {len(ids)} lines to {sink.sub_path}")


def cmd_replay(a):
    from ..adapters.output.jsonl_sink import JsonlResultSink, read_run_logs
    from ..adapters.sandbox.fork_sandbox import ForkSandbox
    from ..adapters.storage.split_dir import DirectorySplit
    from ..application.replay import ReplayRun
    from .container import Container
    split = DirectorySplit(_split_path(a.split))
    sink = JsonlResultSink(a.out)
    entries = [e for d in a.runs for e in read_run_logs(d)]
    if a.biz:
        entries = [e for e in entries if e["business_id"] in a.biz.split(",")]
    c = Container()
    ReplayRun(split, c.canonicalization(sink.log), ForkSandbox(), sink, raw_source=c.raw_source())(entries)


def cmd_context(a):
    from ..adapters.storage.split_dir import DirectorySplit
    from ..application.prompts.answer import API_DOC, business_context
    from .container import Container
    split = DirectorySplit(_split_path(a.split))
    canon = Container().canonicalization()
    d = split.business_dir(a.biz)
    tables, notes = canon.tables(d, split.rulebook())
    print(API_DOC)
    print(business_context(a.biz, canon.readme(d), notes, tables))
    print("# Questions")
    for q in split.questions():
        if q["business_id"] == a.biz:
            print(json.dumps({k: q[k] for k in ("id", "as_of_date", "question")}, ensure_ascii=False))


def cmd_exec_codes(a):
    from ..adapters.output.jsonl_sink import JsonlResultSink
    from ..adapters.sandbox.fork_sandbox import ForkSandbox
    from ..adapters.storage.split_dir import DirectorySplit
    from ..application.replay import ReplayRun
    from .container import Container
    split = DirectorySplit(_split_path(a.split))
    codes = {}
    for f in a.code_files:
        codes.update(json.load(open(f, encoding="utf-8")))
    qs = {q["id"]: q for q in split.questions()}
    entries = [{**{k: qs[i][k] for k in ("id", "business_id", "question", "as_of_date")},
                "final": None, "code": c, "history": [{"code": c}]} for i, c in codes.items() if i in qs]
    if a.fresh and os.path.exists(os.path.join(a.out, "submission.jsonl")):
        os.remove(os.path.join(a.out, "submission.jsonl"))
    sink = JsonlResultSink(a.out, echo=False)
    c = Container()
    ReplayRun(split, c.canonicalization(sink.log), ForkSandbox(), sink, raw_source=c.raw_source())(entries)
    recs = {r["id"]: r for r in sink.records()}
    for e in entries:
        r = recs.get(e["id"], {})
        log = json.load(open(os.path.join(a.out, "logs", f"{e['id']}.json"), encoding="utf-8"))
        err = (log["history"][-1].get("error") or "").strip().splitlines()
        shown = {k: v for k, v in r.items() if k != "id"}
        print(e["id"], json.dumps(shown, ensure_ascii=False)[:300], ("ERROR: " + err[-1][:300]) if err else "")


def cmd_profile(a):
    from ..application.profiling import profile_tables
    from .container import Container
    print(profile_tables(Container().raw_source().load_raw(a.biz_dir)))


def cmd_devcheck(a):
    from .devcheck import check
    for b in a.biz_ids:
        check(b, a.split)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--split", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--biz")
    r.add_argument("--limit", type=int)
    r.add_argument("--bank")
    r.add_argument("--batch", type=int, default=8)
    r.add_argument("--max-fix", type=int, default=1)
    r.add_argument("--no-review", action="store_true", help="skip the reviewer call (old behaviour)")
    r.add_argument("--finalize", action="store_true", help="rewrite submission with one line per question")
    r.set_defaults(fn=cmd_run)
    bl = sub.add_parser("build-library")
    bl.add_argument("--split", required=True)
    bl.set_defaults(fn=cmd_build_library)
    fz = sub.add_parser("finalize")
    fz.add_argument("--split", required=True)
    fz.add_argument("--out", required=True)
    fz.set_defaults(fn=cmd_finalize)
    g = sub.add_parser("gen-loader")
    g.add_argument("biz_dirs", nargs="+")
    g.add_argument("--force", action="store_true")
    g.set_defaults(fn=cmd_gen_loader)
    b = sub.add_parser("build-bank")
    b.add_argument("run_dirs", nargs="+")
    b.add_argument("--bank")
    b.set_defaults(fn=cmd_build_bank)
    bc = sub.add_parser("bank-from-codes")
    bc.add_argument("code_files", nargs="+")
    bc.add_argument("--split", required=True)
    bc.add_argument("--answers", required=True)
    bc.add_argument("--bank")
    bc.add_argument("--no-verify", action="store_true")
    bc.set_defaults(fn=cmd_bank_from_codes)
    s = sub.add_parser("score")
    s.add_argument("answers")
    s.add_argument("submission")
    s.add_argument("--questions")
    s.set_defaults(fn=cmd_score)
    m = sub.add_parser("merge")
    m.add_argument("parts", nargs="+")
    m.add_argument("--split", required=True)
    m.add_argument("--out", required=True)
    m.set_defaults(fn=cmd_merge)
    rp = sub.add_parser("replay")
    rp.add_argument("runs", nargs="+")
    rp.add_argument("--split", required=True)
    rp.add_argument("--out", required=True)
    rp.add_argument("--biz")
    rp.set_defaults(fn=cmd_replay)
    cx = sub.add_parser("context")
    cx.add_argument("--split", required=True)
    cx.add_argument("--biz", required=True)
    cx.set_defaults(fn=cmd_context)
    ec = sub.add_parser("exec-codes")
    ec.add_argument("code_files", nargs="+")
    ec.add_argument("--split", required=True)
    ec.add_argument("--out", required=True)
    ec.add_argument("--fresh", action="store_true", help="start a new submission.jsonl in --out")
    ec.set_defaults(fn=cmd_exec_codes)
    p = sub.add_parser("profile")
    p.add_argument("biz_dir")
    p.set_defaults(fn=cmd_profile)
    d = sub.add_parser("devcheck")
    d.add_argument("biz_ids", nargs="+")
    d.add_argument("--split", default="train")
    d.set_defaults(fn=cmd_devcheck)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
