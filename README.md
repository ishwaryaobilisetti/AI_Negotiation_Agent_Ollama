# AI Negotiation Multi-Agent System

A containerized multi-agent system where two LLM-driven AI agents — one representing the **USA**, the other **China** — negotiate a bilateral trade agreement over several rounds. The system is orchestrated by a **FastAPI** backend, runs fully locally via **Ollama** (Llama 3), persists every negotiation to a JSON log, and scores the final outcome with a keyword-based compromise heuristic.

## How it works

```
Client (cURL / Postman)
        │  POST /negotiate  { "issue": "...", "rounds": 3 }
        ▼
┌─────────────────────────────────────────────────────────────┐
│                     FastAPI orchestrator                    │
│                                                             │
│  for each round:                                            │
│    1. usa_agent  → proposal     (Ollama /api/generate)      │
│    2. china_agent → response    (Ollama /api/generate)      │
│                                                             │
│  calculate_compromise(history)  → compromise_score          │
│  agreement_reached  = score > 0.5                           │
│  append response to negotiation_log.json                    │
└─────────────────────────────────────────────────────────────┘
        │                       │
        ▼                       ▼
   Ollama service         data/trade_positions.json
   (llama3 model)         (loaded at startup)
```

- **Agents** (`agents/negotiator.py`): each `Negotiator` holds its country's persona, priorities, and flexibility. It builds a Chain-of-Thought prompt that injects the current issue and the full transcript, then calls Ollama asynchronously with `httpx` (retries + exponential backoff + a defensive fallback).
- **State**: completed negotiations are appended to `negotiation_log.json` under a threading lock.
- **Scoring** (`scoring.py`): a pure heuristic that tallies concession keywords (`agree`, `accept`, `concede`, ...) against combative keywords (`demand`, `reject`, `refuse`, ...) and normalizes the ratio into `[0.0, 1.0]`.

## Prerequisites

- [Docker](https://docs.docker.com/get-docker/) with Docker Compose v2 (included with Docker Desktop)
- At least 8 GB of free RAM (Llama 3 ≈ 4.7 GB download / ~6 GB RAM when running)

## Quick start (one command)

```bash
docker-compose up --build
```

What happens:

1. The `ollama` service starts, automatically pulls `llama3` (first run only), and exposes port `11434`.
2. The `api` service builds, starts, and exposes `POST /negotiate` on port `8000`.
3. Verify: `curl http://localhost:8000/health`

> On the very first run, wait until the ollama container finishes `ollama pull llama3` (watch `docker-compose logs ollama`). Negotiation requests sent before the model is ready are retried and will eventually fall back to a neutral proposal.

## Usage

```bash
# A 3-round negotiation (default) on technology tariffs
curl -X POST http://localhost:8000/negotiate \
  -H "Content-Type: application/json" \
  -d '{"issue": "Technology Tariffs", "rounds": 3}'

# A single round
curl -X POST http://localhost:8000/negotiate \
  -H "Content-Type: application/json" \
  -d '{"issue": "Trade Agreement", "rounds": 1}'
```

Example response:

```json
{
  "rounds": [
    {
      "round": 1,
      "usa_proposal": "We agree to reduce tariffs on technology products...",
      "china_response": "We accept greater market access for agricultural products..."
    }
  ],
  "outcome": {
    "agreement_reached": true,
    "final_terms": "We agree to reduce tariffs ... We accept greater market access ...",
    "compromise_score": 0.8333
  }
}
```

## API reference

| Endpoint | Method | Request body | Response |
| --- | --- | --- | --- |
| `/negotiate` | `POST` | `{"issue": "string" (required), "rounds": "int (default 3)"}` | `{"rounds": [...], "outcome": {...}}` (200) |
| `/health` | `GET` | — | `{"status": "ok"}` (200) |

Each element of `rounds` contains `round`, `usa_proposal`, and `china_response` (non-empty strings). The `outcome` object always contains `agreement_reached` (bool), `final_terms` (string), and `compromise_score` (float in `[0.0, 1.0]`).

## Running the tests

```bash
docker-compose exec api pytest -v
# or, from a local Python 3.11 environment:
pip install -r requirements.txt
pytest -v
```

The test suite patches the LLM agents with deterministic fakes (built from `data/trade_positions.json`) so it runs without Ollama, and covers: response schemas, exact round counts, non-empty agent texts, outcome types, normalized scores, priority-reference checks, and log-file persistence.

## Project structure

```
├── agents/
│   └── negotiator.py          # Negotiator agent + Ollama integration
├── data/
│   └── trade_positions.json   # Declarative positions, priorities, flexibility
├── tests/
│   └── test_negotiation.py    # Pytest suite
├── .dockerignore
├── .env.example               # Documented env vars (OLLAMA_BASE_URL, ...)
├── docker-compose.yml         # ollama + api orchestration
├── Dockerfile                 # FastAPI service image
├── main.py                    # FastAPI entry point + /negotiate orchestrator
├── ollama-entrypoint.sh       # Pulls the model, then serves Ollama
├── requirements.txt
├── scoring.py                 # Compromise-scoring heuristic
└── negotiation_log.json       # Created at runtime (persisted history)
```

## Configuration

Environment variables (documented in `.env.example`; the compose file sets them for you):

| Variable | Default | Description |
| --- | --- | --- |
| `OLLAMA_BASE_URL` | `http://ollama:11434` | Base URL of the Ollama service. Use `http://localhost:11434` for local (non-Docker) development. |
| `OLLAMA_MODEL` | `llama3` | Model served by Ollama (`mistral`, `gemma`, ... are supported if pulled). |
| `OLLAMA_TIMEOUT` | `120` | Per-request timeout (seconds) for LLM calls. |

### Changing the negotiation topic

All agent goals live in `data/trade_positions.json`. To negotiate **Agricultural Subsidies** instead of **Technology Tariffs**, edit that one file — no Python changes required.

## Troubleshooting

- **`model not found` / negotiation fails**: the `llama3` model was not pulled. Pull it manually:
  ```bash
  docker exec -it ai-negotiation-ollama ollama pull llama3
  ```
- **Slow first request**: the model is being loaded into memory on first use; subsequent requests are faster.
- **Repetitive or random output**: temperature is fixed at `0.2` for determinism. Raise it in `agents/negotiator.py` (`"options": {"temperature": ...}`) for more creative negotiation.
- **Windows volume mount permission issues**: `negotiation_log.json` is written inside the container (`/app`); the `./data` bind mount is read-only for the app's needs.

## Security notes

- No secrets are required by this project. `.env.example` contains placeholders only; never commit a real `.env` file.
- The system is fully local — no external API keys, no cloud LLM calls.
