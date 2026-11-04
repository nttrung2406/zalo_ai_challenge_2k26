"""Parsing of LLM replies (code blocks, JSON objects)."""
import json
import re


def extract_code(text):
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    if m:
        return max(m, key=len)
    return text


def extract_json(text):
    m = re.search(r"```(?:json)?\s*\n(.*?)```", text, re.S)
    s = (m.group(1) if m else text).strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        i, j = s.find("{"), s.rfind("}")
        if i >= 0 and j > i:
            return json.loads(s[i:j + 1])
        raise
