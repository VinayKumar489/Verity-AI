# PROJECT.md — Verity AI: Architecture, Labels, Schemas & AI-Agent Rules

> **This file is the single source of truth for the Verity AI project.**  
> Every AI agent, human developer, or automated system working on this codebase **must read and follow this document first**.

---

## 1. Project Purpose

Verity AI verifies LLM-generated information about Indian government schemes claim by claim.  
Given a user question and an LLM-generated answer, the system:

1. Extracts atomic factual claims from the answer.
2. Retrieves relevant evidence from official government sources.
3. Assesses each claim against that evidence.
4. Produces a structured verification report with labels, confidence scores, reasoning, and provenance.

---

## 2. Pipeline Stages

```
LLM Answer
    │
    ▼
[1] Claim Extraction          verity/claims/
    │   Extract atomic claims from the LLM answer text
    ▼
[2] Hybrid Retrieval          verity/retrieval/
    │   Chroma dense search + BM25 sparse search per claim
    ▼
[3] Evidence Ranking          verity/ranking/
    │   Rerank by: relevance × 0.5 + authority × 0.3 + recency × 0.2
    ▼
[4] Claim-Evidence Matching   verity/verification/
    │   Cross-encoder for top-N passages
    ▼
[5] NLI Verification          verity/verification/
    │   Three-way label: entail / contradict / neutral  (NOT a final label)
    ▼
[6] Source + Temporal         verity/validation/
    │   Validation Checks domain allowlist, staleness, gazette dates
    │   → Produces the FINAL Label (see §3)
    ▼
[7] Provenance Recording      verity/provenance/
    │   Exact quote + source URL + document metadata stored per claim
    ▼
[8] Verification Report       verity/schemas.py → VerificationReport
    │   Structured JSON report with all verdicts and provenance
    ▼
[9] Frontend (future)         Next.js (separate repository, TBD)
```

---

## 3. Final Verification Labels

There are **exactly five** labels.  No others may be invented.

| Label | When to Assign |
|---|---|
| **Supported** | The claim is entailed by ≥1 authoritative, non-stale evidence passage, with no contradicting evidence from equally authoritative sources. |
| **Refuted** | The claim is contradicted by ≥1 authoritative evidence passage. |
| **Insufficient** | Retrieval returned fewer than the minimum required passages, or all NLI results are `neutral`. |
| **Conflicting** | Multiple authoritative sources give irreconcilably different information about the same claim. |
| **Outdated** | The claim was supported by older evidence, but a more recent official document supersedes or amends it. |

### NLI vs. Final Label
The NLI stage produces only a raw three-way relation (`entail` / `contradict` / `neutral`).  
**The NLI relation is never shown to end-users.**  
The final `Label` is assigned by the Source + Temporal Validation stage (stage 6), which applies domain authority, recency, and conflict resolution logic on top of the raw NLI signals.

---

## 4. Schema Summary

All schemas are defined in `verity/schemas.py` (Pydantic v2).

| Model | Key Fields | Notes |
|---|---|---|
| `Label` | 5-value enum | Only valid final output labels |
| `NLIRelation` | 3-value enum | Internal only; never surfaced to users |
| `Claim` | id, text, source_answer_id | Frozen; UUID auto-generated |
| `EvidencePassage` | id, text, doc_id, url, domain, page, published_date, effective_date, authority_score, retrieval_score, rerank_score | Full audit trail for one passage |
| `NLIResult` | relation (NLIRelation), score ∈ [0,1] | Per (claim, passage) pair |
| `ClaimVerdict` | claim, label, confidence ∈ [0,1], evidence[], reasoning, temporal_flags | Final per-claim output |
| `ProvenanceRecord` | claim_id, source, document, passage_id, exact_quote, verdict, timestamp | Audit log entry |
| `VerificationReport` | run_id, query, llm_answer, verdicts[], summary | Top-level pipeline output |

---

## 5. Configuration Rules

- **Model name** is set in `configs/default.yaml` under `llm.model`.  It is **never hardcoded** in any Python source file.
- **API keys** live exclusively in `.env`.  They are never committed to version control.
- Ranking weights (`ranking.relevance + ranking.authority + ranking.recency`) must sum to exactly `1.0`.  Enforced at load time by `RankingWeights`.
- Allowed government domains: `gov.in`, `nic.in` (see `allowed_gov_domains` in `default.yaml`).  The list may be extended in YAML only.

---

## 6. Technology Constraints

| Constraint | Value |
|---|---|
| Python | 3.11 |
| API framework | FastAPI |
| Data models | Pydantic v2 |
| Vector store | Chroma |
| Embeddings | sentence-transformers (CPU-only) |
| Sparse retrieval | rank-bm25 |
| PDF parsing | PyMuPDF |
| LLM SDK | google-genai (`from google import genai`) |
| Hardware | CPU-only laptop; no GPU assumed |
| Language | English only |

---

## 7. Rules for AI Agents Working on This Codebase

> **Any AI agent (Copilot, Gemini, Claude, GPT, etc.) that opens or modifies files in this project must follow these rules without exception.**

### 7.1 Follow This File
Read `PROJECT.md` before making any changes.  If this file and a code comment disagree, this file wins.

### 7.2 Never Invent Evaluation Numbers or Sample Results
Do not fabricate benchmark scores, accuracy metrics, recall numbers, F1 scores, or sample verification results.  Any evaluation number in the codebase must come from an actual run logged under `data/eval/`.

### 7.3 Never Commit Secrets
`.env` and any file containing real API keys must never be staged, committed, or included in diffs.  Use `.env.example` as the template.

### 7.4 Keep Changes Small and Targeted
Prefer small, focused commits over large refactors.  One logical change per commit.  Use the conventional-commits format: `type(scope): description`.

### 7.5 Do Not Add Labels
The five labels in `Label` are final.  Do not add, rename, or remove them without a written design decision logged in `PROJECT.md` and a migration plan for existing data.

### 7.6 Config Over Code
When adding a new tunable parameter, add it to `configs/default.yaml` and `verity/config.py`.  Never hardcode values that might need to change between environments.

### 7.7 Tests Must Pass
Run `pytest` before marking any task done.  Do not leave the test suite in a broken state.

### 7.8 Document Stage Contracts
Each pipeline stage sub-package must have a module-level docstring that specifies its input type, output type, and any side effects (e.g., Chroma writes).

---

## 8. Glossary

| Term | Definition |
|---|---|
| Claim | An atomic, independently verifiable factual assertion extracted from the LLM answer |
| Evidence Passage | A text chunk retrieved from an authoritative source |
| Authority Score | A 0–1 signal boosted for gov.in / nic.in domains |
| NLI | Natural Language Inference — determines logical relation between a claim and a passage |
| Provenance | The full audit trail: exact quote, source URL, document title, timestamp |
| Staleness Threshold | Number of days after which an evidence document is considered potentially outdated (default: 365) |
| Gazette Date | The effective date of a government notification or policy (maps to `effective_date` in `EvidencePassage`) |

---

*Last updated: 2026-11-05 — foundation setup.*
