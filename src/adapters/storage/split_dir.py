"""SplitRepository adapter over a split directory (rulebook.md, calendar.csv, questions.jsonl, data/, answers.jsonl)."""
import os

import pandas as pd

from .jsonl import load_jsonl


class DirectorySplit:
    def __init__(self, split_dir):
        self.dir = split_dir

    def rulebook(self):
        return open(os.path.join(self.dir, "rulebook.md"), encoding="utf-8").read()

    def calendar(self):
        return pd.read_csv(os.path.join(self.dir, "calendar.csv"), parse_dates=["date"])

    def questions(self):
        return load_jsonl(os.path.join(self.dir, "questions.jsonl"))

    def answers(self):
        p = os.path.join(self.dir, "answers.jsonl")
        return {r["id"]: r for r in load_jsonl(p)} if os.path.exists(p) else {}

    def business_dir(self, biz_id):
        return os.path.join(self.dir, "data", biz_id)
