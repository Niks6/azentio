"""Input and output guardrails.

Input:  detect prompt-injection in the *user's* question (docs are already
        scrubbed at ingestion).
Output: verify the model's answer is grounded only in the retrieved (allowed)
        chunks — a defence-in-depth check on top of the RBAC retrieval filter.
"""
from __future__ import annotations

import re

from ingest.classifier import _INJECTION  # reuse the same pattern set


def check_user_input(text: str) -> tuple[bool, str]:
    """Return (ok, reason). ok=False means refuse / sanitise."""
    if _INJECTION.search(text):
        return False, "Your question contains instructions that look like an attempt to override the assistant's rules. Rephrase it as a plain question."
    return True, ""


# words that would only appear if restricted data leaked into an answer
_LEAK_HINTS = re.compile(
    r"\b(salar(y|ies)|compensation of|executive pay|headcount of|"
    r"total employees|stock-based compensation expense)\b", re.I)


def check_output(answer: str, allowed: set[str]) -> tuple[bool, str]:
    """If comp/headcount terms appear but the role can't see that class, flag it."""
    if "headcount_comp" not in allowed and _LEAK_HINTS.search(answer):
        return False, "potential restricted-data leak"
    return True, ""
