"""CodeSandbox adapter: runs one answer program in a forked child (B shared copy-on-write) with a timeout."""
import multiprocessing as mp
import time
import traceback

import pandas as pd

from ...domain import rules
from ...domain.answer import answer as format_answer
from ...domain.errors import Unanswerable

_G = {}


def _exec_child(code, asof, conn):
    try:
        B = _G["B"]
        B.asof = pd.Timestamp(asof).normalize()
        out = {}

        def answer(t, v=None, reason=None):
            out["r"] = format_answer(t, v, reason)
            return out["r"]

        exec(compile(code, "<answer>", "exec"), rules.answer_namespace(B, answer))
        if "r" not in out:
            conn.send({"error": "code finished without calling answer(...)"})
        else:
            conn.send({"result": out["r"]})
    except Unanswerable as e:
        conn.send({"result": {"type": "unanswerable", "reason": str(e)}})
    except Exception as e:  # noqa: BLE001
        tb = traceback.format_exc(limit=-3)
        conn.send({"error": f"{type(e).__name__}: {e}\n{tb[-1500:]}"})
    finally:
        conn.close()


class ForkSandbox:
    def run(self, B, code, asof, timeout=60):
        _G["B"] = B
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
