# schema-agent-harness

A Python 3.11+ harness for **structured LLM outputs**, **Pydantic v2 contracts**, and **tool-calling reliability**.

## Project Structure

```text
.
├── docs/
│   └── ADR-001.md          # Draft ADR: strict JSON schemas, retries, and idempotency
├── src/
│   ├── __init__.py
│   ├── schemas.py          # Strict Pydantic v2 models for spec -> task extraction
│   ├── llm_client.py       # Provider-agnostic async client skeleton with retry hooks
│   └── main.py             # Minimal FastAPI app (/health and /extract stub)
├── tests/
│   └── test_schemas.py     # Unit tests for valid and invalid schema payloads
├── .env.example            # Environment variable template (no secrets committed)
├── .gitignore
└── pyproject.toml
```

## Prerequisites

- Python **3.11+**
- [`uv`](https://docs.astral.sh/uv/) (recommended) or standard `venv` + `pip`

## Setup

### Using `uv` (recommended)

```bash
uv sync
cp .env.example .env
```

### Using standard `venv` + `pip`

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install pydantic fastapi uvicorn httpx pytest python-dotenv
cp .env.example .env
```

Update `.env` with your chosen `LLM_PROVIDER`, `LLM_MODEL`, and credentials (`LLM_API_KEY` or `OLLAMA_BASE_URL`).

## Run the API

```bash
uv run uvicorn src.main:app --reload
```

Verify the endpoints:

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/extract \
  -H "Content-Type: application/json" \
  -d '{"spec_text": "Add webhook signature verification and idempotent retries for billing events."}'
```

## Run Tests

```bash
uv run pytest
```

## Architecture Notes

See [docs/ADR-001.md](docs/ADR-001.md) for the initial design decisions around strict JSON schemas, bounded retries, and idempotency.
