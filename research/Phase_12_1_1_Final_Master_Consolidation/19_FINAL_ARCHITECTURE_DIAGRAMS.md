# 19 — Final Architecture Diagram Specifications (Mermaid)

## 1. Overall System Architecture
```mermaid
flowchart LR
  UI["Next.js 16.4.6 Frontend"] --> API["FastAPI Backend (:8000)"]
  API --> Lock["Single-Worker CPU Lock"]
  Lock --> Asst["AssistantService (A1-A7)"]
  Lock --> Verif["VerificationService (C1-D8)"]
  Asst --> Ollama["Ollama qwen3:4b"]
  Asst --> Gemini["Gemini 2.5 Flash (Opt-In)"]
  Verif --> Ollama
  Verif --> NLI["DeBERTa-v3-small NLI"]
  Asst --> FAISS["Frozen C4 FAISS (1,114 chunks)"]
  Verif --> FAISS
  Asst --> Tavily["ExternalPolicyEvidenceService (Tavily)"]
  Verif --> Tavily
  Verif --> PG["PostgreSQL (6 tables)"]
```

## 2. Research Benchmark Architecture (`LOCAL_C4` / `O0`)
```mermaid
flowchart TD
  In["Benchmark Claim (DEV / TEST)"] --> C3["C3 Scheme-Isolated FAISS (top-3)"]
  C3 --> C4["C4 Compact Matcher (Qwen3-4B)"]
  C4 --> D1["D1 DeBERTa NLI"]
  D1 --> D2["D2 Numerical Consistency"]
  D2 --> D3["D3 Temporal Filter"]
  D3 --> D4["D4 Phase-Aware Contradiction"]
  D4 --> D56["D5 Authority & D6 Provenance"]
  D56 --> D78["D7 Synthesis -> D8 O0 Decision"]
```

## 3. Extended Application Architecture (`EXT-OFFICIAL-V1`)
```mermaid
flowchart TD
  Req["VerifyRequest (OTHER + Consent)"] --> Val["resolve_scheme_context + PII Gate"]
  Val --> Tav["1x Tavily Discovery (gov.in / nic.in)"]
  Tav --> Acq["DocumentAcquirer (25 MiB, Strict TLS, SSRF)"]
  Acq --> Pool["Request-Scoped External Pool (dataclasses.replace)"]
  Pool --> Gate["Cross-Scheme / State / Authority Gate"]
  Gate --> D8Ext["D8 EXT-OFFICIAL-V1 (Authority & Temporal Guards)"]
```

## 4. Local Document Ingestion (`C4`)
```mermaid
flowchart LR
  Src["19 Official Sources (sources.csv)"] --> Load["PyMuPDF / HTML Loader (14 docs)"]
  Load --> Clean["Text Cleaner & Metadata Enricher"]
  Clean --> Chunk["512-char / 64-overlap Chunks (1,114)"]
  Chunk --> Emb["multilingual-e5-small (384-d)"]
  Emb --> Idx["FAISS IndexFlatIP + chunks.json"]
```

## 5. FAISS Retrieval Workflow
```mermaid
flowchart TD
  Q["Claim Query"] --> E["E5 Query Embedding"]
  E --> Ann["FAISS IndexFlatIP ANN Search"]
  Ann --> Iso["Scheme Isolation & Alias Normalization"]
  Iso --> Tmp["Reference-Date Temporal Partition"]
  Tmp --> Top3["Top-3 EvidenceResult (Frozen)"]
```

## 6. Tavily External Retrieval Workflow
```mermaid
flowchart TD
  Q["Minimized Policy Query (<=240 chars)"] --> Tav["Tavily Search (max 5 results)"]
  Tav --> SV["ExternalSourceValidator (gov.in/nic.in + Distinctive Tokens)"]
  SV --> DA["DocumentAcquirer (DNS SSRF + <=3 Redirects + 25 MiB)"]
  DA --> Ch["Chunk + E5 Embed into Temp VectorStore"]
  Ch --> Stamp["Immutable Provenance Stamp (dataclasses.replace)"]
```

## 7. AI Assistant Workflow (`A1-A7`)
```mermaid
flowchart TD
  U["User Question + Provider (Ollama/Gemini)"] --> A1["A1 Validate + PII Guard"]
  A1 --> A2["A2 Adaptive Retrieval (LOCAL_C4 or EXTERNAL_OFFICIAL)"]
  A2 --> A3["A3 Scheme & Temporal Eligibility"]
  A3 --> A45["A4-A5 Prompt + Policy Overlay -> 1 LLM Call"]
  A45 --> A67["A6 Citation Check -> A7 NOT_YET_VERIFIED + Verify Handoff"]
```

## 8. Complete Verification Pipeline (`C1-D8`)
```mermaid
flowchart LR
  Ans["Input Answer"] --> C1["C1 Extract"] --> C2["C2 Classify"] --> R{"Mode?"}
  R -- "LOCAL_C4" --> L["Frozen C4 FAISS"]
  R -- "EXTERNAL_OFFICIAL" --> X["External Pool + Gate"]
  L --> C4["C4 Match"]
  X --> C4
  C4 --> C5["C5 Rank"] --> D16["D1-D6 Signals"] --> D7["D7 Synthesis"] --> D8["D8 Final Verdict"]
```

## 9. Background Verification Job Lifecycle
```mermaid
stateDiagram-v2
  [*] --> QUEUED: POST /verify/jobs (HTTP 202)
  QUEUED --> CANCELLED: POST /cancel
  QUEUED --> RUNNING: Inference Lock Acquired
  RUNNING --> COMPLETED: D8 + Persistence OK
  RUNNING --> FAILED: Unhandled Exception
  QUEUED --> INTERRUPTED: Process Restart
  RUNNING --> INTERRUPTED: Process Restart
```

## 10. Database ER Diagram
```mermaid
erDiagram
  verification_runs ||--o{ claims : has
  verification_runs ||--o{ external_search_logs : logs
  claims ||--o{ evidence_records : retrieves
  claims ||--o{ verification_signals : evaluates
  evidence_records ||--o{ provenance_records : traces
```

## 11. User Interaction Sequence Diagram
```mermaid
sequenceDiagram
  actor User
  participant UI as Next.js UI
  participant API as FastAPI (/verify/jobs)
  participant Worker as VerificationService
  participant DB as PostgreSQL
  User->>UI: Submit Claim + Consent
  UI->>API: POST /api/v1/verify/jobs
  API-->>UI: HTTP 202 (job_id)
  loop Poll Progress
    UI->>API: GET /verify/jobs/{job_id}
  end
  API->>Worker: Run C1-D8 (Single Lock)
  Worker->>DB: Persist Run, Claims, Evidence, Signals
  UI->>API: GET /verify/jobs/{job_id}/result
  API-->>UI: VerifyResponse (SUPPORTED / EXT-OFFICIAL-V1)
```

## 12. Decision Aggregation Workflow (`D8`)
```mermaid
flowchart TD
  D7["D7 Signal Bundle"] --> Elig["D8.1 Evidence Eligibility"]
  Elig --> ExtG{"EXT-OFFICIAL-V1?"}
  ExtG -- "Yes" --> Guard["Exclude NOT_RELEVANT + Authority-Aware + Confirmed Temporal"]
  ExtG -- "No (O0)" --> Cat["D8.2 6-Class Adjudication"]
  Guard --> Cat
  Cat --> Str["D8.3 Strength & Explanation"] --> Over["D8.4 Overall Aggregation"]
```
