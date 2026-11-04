"""Submission record formatting (rulebook §9: one format per answer type)."""
import datetime as dt
import math

import numpy as np
import pandas as pd

from .numbers import round_half_up


def answer(type_, value=None, reason=None):
    """Build the submission record for one question; normalizes numeric types."""
    if type_ in ("unanswerable",):
        return {"type": "unanswerable", "reason": reason or ""}
    if type_ == "abstain":
        return {"type": "abstain"}
    if type_ == "number":
        v = float(value)
        if math.isnan(v) or math.isinf(v):
            raise ValueError("NaN answer")
        v = round(v, 2)
        value = int(v) if float(v).is_integer() else v
    elif type_ == "percent":
        value = round_half_up(float(value), 2)
    elif type_ == "date":
        value = value if isinstance(value, str) else pd.Timestamp(value).strftime("%Y-%m-%d")
    elif type_ == "boolean":
        value = bool(value)
    elif type_ == "string":
        value = str(value)
    elif type_ == "list":
        value = [_jsonable(v) for v in list(value)]
    elif type_ == "table":
        value = {"columns": [str(c) for c in value["columns"]],
                 "rows": [[_jsonable(v) for v in r] for r in value["rows"]]}
    return {"type": type_, "answer": value}


def _jsonable(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return int(f) if f.is_integer() else round(f, 2)
    if isinstance(v, (pd.Timestamp, dt.date)):
        return pd.Timestamp(v).strftime("%Y-%m-%d")
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v
