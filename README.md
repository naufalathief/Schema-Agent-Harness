# schema-agent-harness

A production-oriented Python 3.11+ harness for **structured LLM outputs**, **strict Pydantic v2 contracts**, **bounded retry/repair loops**, **SQLite idempotency**, and **deterministic offline evaluation**.

## Why This Exists

Turning messy feature requests, meeting notes, and multilingual specs into executable engineering tasks with LLMs breaks down in production when prompts are treated as loose text APIs:

- **Contract drift & invalid graphs:** Models emit extra keys, drop required acceptance criteria, return truncated JSON, or invent circular/missing task dependencies.
- **Mixed failure modes:** Transient `429`/`503` transport faults require exponential backoff, `401`/`403` auth errors must fail fast, and schema errors require targeted compact repair feedback—all bounded by a hard latency SLA.
- **Unsafe retries & hidden fallbacks:** Replaying an extraction request without idempotency wastes LLM quota or duplicates downstream tool actions, while silently falling back to mock data masks broken production credentials.

`schema-agent-harness` wraps LLM generation behind strict Pydantic v2 models (`extra="forbid"`, whitespace normalization, DAG cycle detection), explicit HTTP error contracts (`409` / `422` / `502` / `504`), and a repeatable 12-case evaluation harness.

## Repository Structure

```text
.
├── .github/workflows/
│   └── ci.yml                  # GitHub Actions CI (uv sync, pytest -W error, eval gate)
├── docs/
│   └── ADR-001.md              # Accepted ADR: strict schemas, bounded retries, idempotency
├── scripts/
│   └── run_evals.py            # CLI wrapper for running the evaluation suite
├── src/
│   ├── __init__.py
│   ├── schemas.py              # Strict Pydantic v2 contracts + DAG cycle validation
│   ├── llm_client.py           # GeminiRestProvider, MockProvider, extract_with_repair, L1/L2/L3
│   ├── idempotency.py          # SQLite WAL Idempotency-Key store + canonical SHA-256 hashing
│   ├── eval_runner.py          # Automated eval engine, metrics, secret-leak audit, threshold gate
│   └── main.py                 # FastAPI app (/health, /extract) with DI & error mapping
├── tests/
│   ├── evals/cases.jsonl       # 12-case golden dataset (baseline, adversarial, retry, cycle)
│   ├── test_schemas.py         # Contract & invariant unit tests
│   ├── test_llm_client.py      # Retry, repair, fail-fast 401, deadline, and MOCK_MODE tests
│   ├── test_idempotency.py     # SQLite store, replay, and 409 Conflict tests
│   └── test_eval_runner.py     # Dataset, subprocess CLI, secret-leak, and threshold tests
├── .env.example
├── .gitignore
├── pyproject.toml
└── uv.lock
```

## Stacked PR Chain & Merge Order

Feature development is organized as a linear stack of small, reviewable branches:

```text
main (5c264b5)
 └── feat/llm-retry-repair    # PR #1: Gemini REST client, split retry/repair loop, L1/L2/L3 meta
      └── feat/idempotency-sqlite  # PR #2: SQLite Idempotency-Key store, replay & 409 Conflict
           └── feat/eval-harness   # PR #3: 12-case golden dataset, eval CLI, CI, docs packaging
```

**Recommended merge order:**
1. Merge `feat/llm-retry-repair` into `main` first.
2. Retarget (or rebase) and merge `feat/idempotency-sqlite` into `main`.
3. Retarget (or rebase) and merge `feat/eval-harness` into `main`.

## Key Engineering Choices

- **Header-only Gemini REST via `httpx.AsyncClient`:** Calls Gemini `generateContent` directly without SDK lock-in (`google-genai` is not used). Sends credentials strictly in the `x-goog-api-key` header—never in request URLs, exception messages, or logs.
- **Explicit `MOCK_MODE` gating:** `MockProvider` activates **only** when `MOCK_MODE=true` (strict match). When `MOCK_MODE` is false or unset and `LLM_API_KEY` is missing, the API fails explicitly with HTTP `502` (`missing_config`) instead of silently returning mock data.
- **Bounded split retries (15s wall-clock deadline):** `extract_with_repair()` enforces a hard 15s deadline across all attempts, allowing up to **2 transport retries** (`408`/`429`/`5xx`/timeouts with exponential backoff + jitter; fail-fast on `401`/`403`) and up to **2 schema-repair retries** feeding back only compact, secret-redacted Pydantic validation errors (`include_input=False`, `include_url=False`).
- **SQLite `Idempotency-Key` store:** Optional `Idempotency-Key` header is backed by a lightweight WAL-mode SQLite store (`IDEMPOTENCY_DB_PATH`, default `data/idempotency.db`). Matching canonical SHA-256 hashes replay immediately without calling the LLM (`meta.idempotency_replayed: true`); mismatched payloads fail with `409 Conflict`.
- **`L1/L2/L3` redacted metadata:** Every `200 OK` response returns progressive-disclosure tiers in `meta.tiers`—compact summary (`l1`), scannable task list (`l2`), and full breakdown with dependency graph and secret-redacted `repair_history` (`l3`).
- **Explicit HTTP error mapping:** `409` (idempotency payload conflict), `422` (request validation or schema-repair exhaustion), `502` (upstream auth, transport exhaustion, or missing config), `504` (wall-clock deadline exceeded).

## Quickstart

### 1. Install dependencies

```bash
uv sync
cp .env.example .env
```

### 2. Run the API locally in deterministic mock mode

```bash
MOCK_MODE=true uv run uvicorn src.main:app --reload
```

For live Gemini extraction, set `MOCK_MODE=false`, `LLM_PROVIDER=gemini`, `LLM_MODEL=gemini-2.5-flash`, and `LLM_API_KEY=<your-key>` in `.env` (never committed).

### 3. Run the strict test suite

```bash
uv run pytest -v -W error
```

### 4. Run the offline-mock evaluation CLI

```bash
uv run python scripts/run_evals.py \
  --cases tests/evals/cases.jsonl \
  --mode offline-mock \
  --format table \
  --out artifacts/eval_report.json
```

Use `--format json` for machine-readable output or adjust gating thresholds with `--min-pass-rate` and `--min-schema-validity-rate`.

## API Usage (`curl` Examples)

### Baseline extraction (`POST /extract`)

```bash
curl -sS -X POST http://127.0.0.1:8000/extract \
  -H "Content-Type: application/json" \
  -d '{
    "spec_text": "Add webhook signature verification and idempotent retries for billing events.",
    "project_context": "FastAPI service backed by SQLite."
  }' | jq .
```

### Idempotent replay (`meta.idempotency_replayed: true`)

Send the same `Idempotency-Key` and payload twice. The first call executes and caches the validated response (`idempotency_replayed: false`); the second returns the cached response immediately without invoking the LLM (`idempotency_replayed: true`):

```bash
# First request -> 200 OK (meta.idempotency_replayed: false)
curl -sS -X POST http://127.0.0.1:8000/extract \
  -H "Content-Type: application/json" \
  -H "Idempotency-Key: demo-billing-001" \
  -d '{"spec_text": "Add webhook signature verification and idempotent retries for billing events."}' | jq '.meta.idempotency_replayed'

# Replayed request -> 200 OK (meta.idempotency_replayed: true, 0 LLM calls)
curl -sS -X POST http://127.0.0.1:8000/extract \
  -H "Content-Type: application/json" \
  -H "Idempotency-Key: demo-billing-001" \
  -d '{"spec_text": "Add webhook signature verification and idempotent retries for billing events."}' | jq '.meta.idempotency_replayed'
```

### Idempotency payload mismatch (`409 Conflict`)

Reusing an existing `Idempotency-Key` with a different payload is rejected before calling the LLM:

```bash
# Conflicting request -> 409 Conflict
curl -i -X POST http://127.0.0.1:8000/extract \
  -H "Content-Type: application/json" \
  -H "Idempotency-Key: demo-billing-001" \
  -d '{"spec_text": "Build an entirely different CSV invoice export pipeline."}'
```

## Latest `offline-mock` Evaluation Snapshot

Measured against [tests/evals/cases.jsonl](tests/evals/cases.jsonl) via `uv run python scripts/run_evals.py --mode offline-mock`:

| Metric | Value |
| --- | --- |
| Total Cases | `12` |
| Pass Rate | `100.00%` (`12/12`) |
| Schema Validity Rate | `100.00%` (`8/8` expected-success cases) |
| Reliability Grades | `clean=4`, `repaired=4`, `degraded=4` |
| Schema Repairs | total `6` / mean `0.500` |
| Transport Retries | total `2` / mean `0.167` |
| Latency (`p50` / `p95`) | `4.88 ms` / `32.19 ms` |
| Secret Leakage Detected | `0` |

## Production Hardening Roadmap

- **Lifespan HTTP connection pooling:** Share a single pooled `httpx.AsyncClient` via FastAPI `lifespan` instead of instantiating per-request clients in `get_extraction_client`.
- **In-flight idempotency locking & TTL:** Reserve keys with an `IN_PROGRESS` state (or Redis/Postgres distributed lock) to deduplicate simultaneous requests, add `expires_at` pruning, and namespace keys per tenant.
- **`Retry-After` & circuit breaking:** Honor upstream `Retry-After` headers on `429`/`503` (bounded by remaining deadline) and add circuit-breaking plus per-caller rate limiting.
- **Distinct auth error codes & caller auth:** Separate caller authentication (`401`/`403`) from upstream credential failures (`502`/`503` readiness degradation) and add prompt/schema version fields to request hashing.

## Architecture Decision Record

See [docs/ADR-001.md](docs/ADR-001.md) (`Accepted`) for the design rationale behind strict JSON schemas, bounded retries, and idempotency.
