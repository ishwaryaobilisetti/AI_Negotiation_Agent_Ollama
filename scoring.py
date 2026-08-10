"""Heuristic scoring of a negotiation outcome.

The compromise score is derived purely from keyword analysis of the
negotiation transcript, so it never requires an LLM call. It counts
concession-oriented language against combative language and normalizes
the result to the inclusive range [0.0, 1.0].
"""

from typing import Dict, List

CONCESSION_KEYWORDS = [
    "agree", "accept", "concede", "compromise", "concession",
    "reduce", "lower", "cut", "decrease", "offer", "open to",
    "willing", "support", "flexible", "adjust", "accommodate",
    "negotiable", "settle", "mutual", "collaborate",
]

COMBATIVE_KEYWORDS = [
    "demand", "refuse", "reject", "never", "ultimatum", "threaten",
    "hostile", "unacceptable", "non-negotiable", "must accept",
    "stand firm", "withdraw", "block", "escalate",
]


def _count_keywords(text: str, keywords: List[str]) -> int:
    lowered = text.lower()
    return sum(lowered.count(keyword) for keyword in keywords)


def calculate_compromise(history: List[Dict], positions: Dict) -> float:
    """Return a normalized compromise score in [0.0, 1.0].

    Args:
        history: Full array of rounds, each with `usa_proposal` and
            `china_response` keys.
        positions: Initial country configurations (unused by the heuristic,
            kept in the signature for API consistency).

    Returns:
        A float in [0.0, 1.0] where higher values indicate more compromise.
    """
    concessions = 0
    combative = 0

    for entry in history:
        for field in ("usa_proposal", "china_response"):
            text = str(entry.get(field, ""))
            concessions += _count_keywords(text, CONCESSION_KEYWORDS)
            combative += _count_keywords(text, COMBATIVE_KEYWORDS)

    total = concessions + combative
    if total == 0:
        # No signal in either direction: report a neutral midpoint.
        return 0.5

    return round(concessions / total, 4)
