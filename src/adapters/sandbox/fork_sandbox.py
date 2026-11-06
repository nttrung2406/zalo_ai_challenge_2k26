"""CodeSandbox adapter: runs one answer program in a forked child (B shared copy-on-write) with a timeout.

`env` adds extra read-only globals for the program (e.g. RAW, README and the raw-table helpers); the child is a
fork, so whatever the program mutates never reaches the parent. Anything the program prints is returned as
"stdout" (truncated) so a reviewer can see diagnostics.
"""
import contextlib
import io
import multiprocessing as mp
import time
import traceback

import pandas as pd

from ...domain import rules
from ...domain.answer import answer as format_answer
from ...domain.errors import Unanswerable

_G = {}
_MAX_OUT = 1500


def _exec_child(code, asof, conn):
    buf = io.StringIO()
    msg = None
    try:
        B = _G["B"]
        B.asof = pd.Timestamp(asof).normalize()
        if hasattr(B, "restrict_to_asof"):  # the child is a fork: the parent's B keeps every row
            B.restrict_to_asof()
        out = {}

        def answer(t, v=None, reason=None):
            out["r"] = format_answer(t, v, reason)
            return out["r"]

        ns = rules.answer_namespace(B, answer)
        for k, v in (_G.get("env") or {}).items():
            ns.setdefault(k, v)
        with contextlib.redirect_stdout(buf):
            exec(compile(code, "<answer>", "exec"), ns)
        msg = {"error": "code finished without calling answer(...)"} if "r" not in out else {"result": out["r"]}
    except Unanswerable as e:
        msg = {"result": {"type": "unanswerable", "reason": str(e)}}
    except Exception as e:  # noqa: BLE001
        tb = traceback.format_exc(limit=-3)
        msg = {"error": f"{type(e).__name__}: {e}\n{tb[-1500:]}"}
    finally:
        printed = buf.getvalue()
        if msg is not None and printed.strip():
            msg["stdout"] = printed[-_MAX_OUT:]
        try:
            conn.send(msg if msg is not None else {"error": "child aborted"})
        finally:
            conn.close()


class ForkSandbox:
    def run(self, B, code, asof, timeout=60, env=None):
        _G["B"] = B
        _G["env"] = env
        ctx = mp.get_context("fork")
        a, b = ctx.Pipe(duplex=False)
        p = ctx.Process(target=_exec_child, args=(code, asof, b))
        t0 = time.time()
        p.start()
        b.close()
        res = {"error": "timeout"}
        if a.poll(timeout):
            try:
                res = a.recv()
            except EOFError:
                res = {"error": "child crashed"}
        p.join(1)
        if p.is_alive():
            p.kill()
        res["sec"] = round(time.time() - t0, 2)
        return res
