"""Scoring of the answers"""
from __future__ import annotations

from math_verify import parse, verify


def last_boxed(text: str) -> str:
    """Brace-balanced content of the last \\boxed{…} (display only)."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return ""
    depth, out = 1, []
    for c in text[start + len("\\boxed{"):]:
        depth += (c == "{") - (c == "}")
        if depth == 0:
            break
        out.append(c)
    return "".join(out).strip()


def is_correct(response: str, gold: str) -> bool:
    try:
        return bool(verify(parse(f"\\boxed{{{gold}}}"), parse(response)))
    except Exception:
        return False
