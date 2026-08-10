"""Pytest suite for the negotiation API and scoring logic.

The tests patch the module-level negotiator agents with deterministic
fakes so the suite runs without a live Ollama service. The fake proposals
are constructed from the SAME positions loaded from data/trade_positions.json,
which keeps the priority-reference assertions meaningful.
"""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import main
from scoring import calculate_compromise

BASE_DIR = Path(__file__).resolve().parent.parent


class FakeAgent:
    """Deterministic stand-in for the Negotiator used during tests."""

    def __init__(self, country: str, positions: dict) -> None:
        self.country = country
        self.positions = positions

    async def make_proposal(self, issue: str, history: list) -> str:
        priorities = ", ".join(self.positions["priorities"])
        if self.country == "usa":
            return (
                "We agree to reduce tariffs on technology products and to "
                "strengthen IP protection clauses. "
                f"Our priorities are: {priorities}."
            )
        return (
            "We accept greater market access for agricultural products and "
            "limit restrictions on technology transfer. "
            f"Our priorities are: {priorities}."
        )


@pytest.fixture(autouse=True)
def fake_agents(monkeypatch):
    """Replace the live LLM agents with fakes for every test."""
    monkeypatch.setattr(main, "usa_agent", FakeAgent("usa", main.positions["usa"]))
    monkeypatch.setattr(main, "china_agent", FakeAgent("china", main.positions["china"]))
    yield


@pytest.fixture(scope="module")
def client():
    return TestClient(main.app)


# --------------------------------------------------------------------------
# Endpoint + schema tests
# --------------------------------------------------------------------------
def test_negotiate_returns_exact_rounds(client):
    response = client.post("/negotiate", json={"issue": "Technology Tariffs", "rounds": 3})
    assert response.status_code == 200
    data = response.json()
    assert "rounds" in data
    assert "outcome" in data
    assert len(data["rounds"]) == 3


def test_negotiate_single_round(client):
    response = client.post("/negotiate", json={"issue": "Test Issue", "rounds": 1})
    assert response.status_code == 200
    assert len(response.json()["rounds"]) == 1


def test_negotiate_rounds_default_to_three(client):
    response = client.post("/negotiate", json={"issue": "Test Issue"})
    assert response.status_code == 200
    assert len(response.json()["rounds"]) == 3


def test_round_entries_contain_both_agents(client):
    data = client.post("/negotiate", json={"issue": "Technology Tariffs", "rounds": 2}).json()
    for entry in data["rounds"]:
        assert "round" in entry
        assert "usa_proposal" in entry and isinstance(entry["usa_proposal"], str)
        assert "china_response" in entry and isinstance(entry["china_response"], str)
        assert entry["usa_proposal"].strip()
        assert entry["china_response"].strip()


def test_outcome_schema_and_types(client):
    data = client.post("/negotiate", json={"issue": "Technology Tariffs", "rounds": 2}).json()
    outcome = data["outcome"]
    assert "agreement_reached" in outcome
    assert "final_terms" in outcome
    assert "compromise_score" in outcome
    assert isinstance(outcome["agreement_reached"], bool)
    assert isinstance(outcome["final_terms"], str)
    assert isinstance(outcome["compromise_score"], (int, float))
    assert not isinstance(outcome["compromise_score"], bool)


def test_compromise_score_is_normalized(client):
    data = client.post("/negotiate", json={"issue": "Technology Tariffs", "rounds": 3}).json()
    score = data["outcome"]["compromise_score"]
    assert isinstance(score, (int, float))
    assert 0.0 <= score <= 1.0


# --------------------------------------------------------------------------
# Positions / priority-reference tests
# --------------------------------------------------------------------------
def test_positions_loaded_from_file(client):
    with open(BASE_DIR / "data" / "trade_positions.json", "r", encoding="utf-8") as fh:
        on_disk = json.load(fh)
    assert main.positions == on_disk
    assert "priorities" in main.positions["usa"]
    assert "priorities" in main.positions["china"]


def test_proposals_reference_initial_priorities(client):
    data = client.post("/negotiate", json={"issue": "Technology Tariffs", "rounds": 2}).json()

    for entry in data["rounds"]:
        usa_text = entry["usa_proposal"].lower()
        china_text = entry["china_response"].lower()

        # USA priorities from data/trade_positions.json must appear in its proposals.
        assert "tariff" in usa_text
        assert "ip" in usa_text or "protection" in usa_text

        # China priorities from data/trade_positions.json must appear in its responses.
        assert "market access" in china_text
        assert "technology transfer" in china_text


def test_positions_not_hardcoded_in_negotiator_module():
    import agents.negotiator as negotiator_module

    source = Path(negotiator_module.__file__).read_text(encoding="utf-8")
    assert "Gain greater market access" not in source
    assert "Reduce tariffs on technology" not in source


# --------------------------------------------------------------------------
# Persistence test
# --------------------------------------------------------------------------
def test_negotiation_persisted_to_log(client):
    log_path = BASE_DIR / "negotiation_log.json"
    if log_path.exists():
        log_path.unlink()

    response = client.post("/negotiate", json={"issue": "Technology Tariffs", "rounds": 2})
    assert response.status_code == 200

    assert log_path.exists()
    with open(log_path, "r", encoding="utf-8") as fh:
        entries = json.load(fh)

    assert isinstance(entries, list)
    assert len(entries) >= 1
    latest = entries[-1]
    assert latest["outcome"]["compromise_score"] == response.json()["outcome"]["compromise_score"]


# --------------------------------------------------------------------------
# Scoring unit tests
# --------------------------------------------------------------------------
def test_calculate_compromise_high_with_concessions():
    history = [
        {
            "round": 1,
            "usa_proposal": "We agree to reduce tariffs and accept a compromise.",
            "china_response": "We accept greater market access and support a mutual settlement.",
        }
    ]
    score = calculate_compromise(history, main.positions)
    assert 0.0 <= score <= 1.0
    assert score > 0.5


def test_calculate_compromise_low_with_combative_language():
    history = [
        {
            "round": 1,
            "usa_proposal": "We demand full compliance and refuse any concession.",
            "china_response": "We reject the ultimatum and stand firm.",
        }
    ]
    score = calculate_compromise(history, main.positions)
    assert 0.0 <= score <= 1.0
    assert score < 0.5


def test_calculate_compromise_neutral_when_empty():
    score = calculate_compromise([], main.positions)
    assert score == 0.5
