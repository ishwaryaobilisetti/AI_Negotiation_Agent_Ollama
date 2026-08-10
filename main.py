"""FastAPI orchestrator for the two-agent negotiation simulation.

The app loads the initial country positions at startup, exposes a
POST /negotiate endpoint that alternates turns between the USA and China
negotiator agents, scores the final transcript, and persists every
completed negotiation to negotiation_log.json.
"""

import json
import logging
import os
from pathlib import Path
from threading import Lock

from fastapi import FastAPI
from pydantic import BaseModel

from agents.negotiator import Negotiator
from scoring import calculate_compromise

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "trade_positions.json"
LOG_FILE = BASE_DIR / "negotiation_log.json"

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://ollama:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")
OLLAMA_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "120"))

AGREEMENT_THRESHOLD = 0.5
MAX_FINAL_TERMS_LENGTH = 500

_log_lock = Lock()


def load_positions() -> dict:
    """Read the declarative country positions from the JSON data file."""
    with open(DATA_FILE, "r", encoding="utf-8") as fh:
        return json.load(fh)


positions = load_positions()

usa_agent = Negotiator(
    country="usa",
    positions=positions["usa"],
    ollama_url=OLLAMA_BASE_URL,
    model=OLLAMA_MODEL,
    timeout=OLLAMA_TIMEOUT,
)
china_agent = Negotiator(
    country="china",
    positions=positions["china"],
    ollama_url=OLLAMA_BASE_URL,
    model=OLLAMA_MODEL,
    timeout=OLLAMA_TIMEOUT,
)

app = FastAPI(title="AI Negotiation Multi-Agent System", version="1.0.0")


class NegotiateRequest(BaseModel):
    """Request schema for the negotiation simulation."""

    issue: str
    rounds: int = 3


@app.get("/health")
async def health() -> dict:
    """Simple liveness probe."""
    return {"status": "ok"}


@app.post("/negotiate")
async def negotiate(request: NegotiateRequest) -> dict:
    """Run the negotiation loop and return rounds + outcome."""
    rounds = max(1, request.rounds)
    history: list = []

    for round_number in range(1, rounds + 1):
        usa_proposal = await usa_agent.make_proposal(request.issue, history)
        entry = {"round": round_number, "usa_proposal": usa_proposal}
        history.append(entry)

        china_response = await china_agent.make_proposal(request.issue, history)
        entry["china_response"] = china_response

        logger.info("Round %d/%d completed", round_number, rounds)

    score = calculate_compromise(history, positions)
    outcome = {
        "agreement_reached": score > AGREEMENT_THRESHOLD,
        "final_terms": _summarize_final_terms(history),
        "compromise_score": score,
    }

    response = {"rounds": history, "outcome": outcome}
    append_log(response)
    return response


def _summarize_final_terms(history: list) -> str:
    """Build a human-readable summary of the last exchange."""
    if not history:
        return "No terms were proposed during the negotiation."

    last = history[-1]
    terms = " ".join(
        part
        for part in (
            last.get("usa_proposal"),
            last.get("china_response"),
        )
        if part
    )
    return " ".join(terms.split())[:MAX_FINAL_TERMS_LENGTH]


def append_log(response: dict) -> None:
    """Persist a completed negotiation to negotiation_log.json (append mode)."""
    with _log_lock:
        entries: list = []
        if LOG_FILE.exists():
            try:
                with open(LOG_FILE, "r", encoding="utf-8") as fh:
                    entries = json.load(fh)
            except (json.JSONDecodeError, OSError):
                logger.warning("Could not parse existing %s; starting fresh.", LOG_FILE.name)
                entries = []

        entries.append(response)

        with open(LOG_FILE, "w", encoding="utf-8") as fh:
            json.dump(entries, fh, indent=2)
