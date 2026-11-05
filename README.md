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

# 6. Start API (once implemented)
uvicorn verity.api.app:app --reload
```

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
