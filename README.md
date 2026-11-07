# Verity AI

> **Claim-by-claim verification of Indian government scheme information.**

Verity AI fact-checks LLM-generated answers about Indian government schemes by extracting atomic claims and verifying each one against official government sources using a multi-stage pipeline.

---

## Quick Start

```bash
# 1. Clone & enter
git clone <repo-url>
cd "Verity AI"

# 2. Create environment (Python 3.11+)
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux / macOS

# 3. Install (dev mode)
pip install -e ".[dev]"

# 4. Configure secrets
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY

# 5. Run tests
pytest

# 6. Start API backend
uvicorn verity.api.main:app --host 0.0.0.0 --port 8000 --reload
```

---

## FastAPI Backend

Verity AI includes a lightweight, modular FastAPI backend foundation configured for asynchronous operation.

### Running the Backend

From the project root:

```bash
# Using uvicorn directly
uvicorn verity.api.main:app --host 0.0.0.0 --port 8000 --reload

# Or via Python module execution
python -m verity.api.main
```

### Endpoints and Documentation

| Endpoint | Method | Description | URL |
|---|---|---|---|
| **Root Info** | `GET` | Service metadata & status | [http://localhost:8000/](http://localhost:8000/) |
| **Liveness Check** | `GET` | Process health check | [http://localhost:8000/health](http://localhost:8000/health) |
| **Versioned Health** | `GET` | API v1 structured health | [http://localhost:8000/api/v1/health](http://localhost:8000/api/v1/health) |
| **Interactive Docs** | `GET` | Swagger UI documentation | [http://localhost:8000/docs](http://localhost:8000/docs) |
| **Alternative Docs** | `GET` | ReDoc API documentation | [http://localhost:8000/redoc](http://localhost:8000/redoc) |
| **OpenAPI Schema** | `GET` | JSON OpenAPI specification | [http://localhost:8000/openapi.json](http://localhost:8000/openapi.json) |

### CORS Configuration

CORS origins are managed through `configs/default.yaml` under `api.cors_origins` and can be overridden via environment variables for staging and production:

- **Default Allowed Origins**: `http://localhost:3000`, `http://localhost:5173`, `http://127.0.0.1:3000`, `http://127.0.0.1:5173`
- **Environment Variable Override**: Set `API__CORS_ORIGINS='["https://app.verityai.gov.in"]'` in your production deployment or `.env`.
- **Security Rule**: Unrestricted wildcard (`*`) origins with `allow_credentials=True` are explicitly prevented. Credentials are automatically disabled if wildcard origins are configured.

---

## Architecture

See [`PROJECT.md`](PROJECT.md) for the full architecture document, label definitions, schema descriptions, and rules for AI agents working on this codebase.

---

## Verification Labels

| Label | Meaning |
|---|---|
| **Supported** | All checked claims are backed by authoritative evidence |
| **Refuted** | At least one claim is directly contradicted by evidence |
| **Insufficient** | Too little evidence to reach a verdict |
| **Conflicting** | Evidence sources give irreconcilably different information |
| **Outdated** | The claim was once true but the evidence is now superseded |

---

## Project Structure

```
Verity AI/
├── verity/                 # Main Python package
│   ├── config.py           # Settings (YAML + env-vars)
│   ├── schemas.py          # Pydantic v2 data models
│   ├── pipeline.py         # Orchestrator (wired incrementally)
│   ├── llm/
│   │   └── gemini_client.py  # Gemini API wrapper (cached, retried)
│   ├── ingestion/          # PDF → chunks → Chroma
│   ├── claims/             # Claim extraction
│   ├── retrieval/          # Hybrid RAG (dense + BM25)
│   ├── ranking/            # Evidence re-ranking
│   ├── verification/       # NLI claim-evidence matching
│   ├── validation/         # Source & temporal validation
│   ├── provenance/         # Provenance record building
│   └── api/                # FastAPI routes
├── configs/
│   └── default.yaml        # All runtime configuration
├── data/
│   ├── raw/                # Source PDFs (git-ignored)
│   ├── processed/          # Chunked passages
│   └── eval/               # Evaluation sets
├── scripts/                # Utility scripts
├── tests/                  # pytest suite
├── .env.example
├── requirements.txt
└── pyproject.toml
```

---

## Configuration

All tunable parameters live in [`configs/default.yaml`](configs/default.yaml).  
The LLM model name is **never** hardcoded in source — it is always read from config.

---

## License

MIT
