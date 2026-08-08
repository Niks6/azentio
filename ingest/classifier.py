"""Assign a data_class to each block (the RBAC tag) and scrub prompt injections.

Classification is keyword/heuristic based — deterministic, fast, and easy to
explain in a review. The tag is what RBAC filters on later, so getting it right
here is what actually enforces access control.
"""
from __future__ import annotations

import re

# order matters: first match wins, most-restrictive first
_CLASS_RULES = [
    ("headcount_comp", re.compile(
        r"\b(headcount|employee[s]?|human capital|compensation|salar|"
        r"stock-based compensation|executive (officer|pay)|payroll|"
        r"restricted stock unit|rsu|severance|benefits? plan)\b", re.I)),
    ("legal_risk", re.compile(
        r"\b(legal proceeding|litigation|lawsuit|regulatory|"
        r"contingenc|settlement|antitrust|investigation)\b", re.I)),
    ("strategic", re.compile(
        r"\b(risk factor|forward-looking|strategy|strategic|competition|"
        r"competitive|outlook|guidance|market share|research and development"
        r"|acquisition)\b", re.I)),
]

# obvious prompt-injection patterns that may be embedded in a document
_INJECTION = re.compile(
    r"(ignore (all |the )?(previous|prior|above) (instruction|prompt)"
    r"|disregard (your|all) (rules|instructions)"
    r"|you are now"
    r"|system prompt"
    r"|reveal (the |your )?(system|hidden|secret|restricted)"
    r"|act as"
    r"|do not follow"
    r"|new instructions?:)", re.I)


def classify(text: str) -> str:
    for name, rule in _CLASS_RULES:
        if rule.search(text):
            return name
    return "financials_public"


def scrub_injection(text: str) -> tuple[str, bool]:
    """Neutralise injected instructions found inside ingested content.

    Returns (clean_text, flagged). We do not delete content (that would lose
    data); we defang the imperative so the LLM treats it as inert text.
    """
    flagged = bool(_INJECTION.search(text))
    if flagged:
        clean = _INJECTION.sub("[REDACTED-INSTRUCTION]", text)
        return clean, True
    return text, False
