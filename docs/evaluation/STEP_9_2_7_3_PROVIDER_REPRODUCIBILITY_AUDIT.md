# Verity AI — Step 9.2.7.3: Provider Configuration and Reproducibility Audit

**Date:** 2026-11-08  
**Author:** Antigravity AI Engineering  
**Scope:** LLM Providers (`verity/llm/`), Configuration (`configs/default.yaml`, `verity/config.py`), Evaluation Runner & Checkpoint System (`verity/evaluation/eval_runner.py`), Cache Subsystems, and Reproducibility Test Suite (`tests/test_provider_reproducibility.py`).  
**Status:** Audit Completed & Hardened — 10/10 Reproducibility Tests Passed, 1,062 Total Tests Passing Green.

---

## 1. Provider Architecture

Verity AI supports a tri-provider LLM integration architecture adhering to a unified, thread-safe abstract interface:

```mermaid
flowchart TD
    subgraph Client Architecture
        A[BaseLLMClient Interface<br/>verity/llm/base.py] --> B[GroqClient<br/>Primary Benchmark Provider]
        A --> C[OllamaClient<br/>Local Controlled Experimentation]
        A --> D[GeminiClient<br/>Cloud Fallback / Additional Provider]
    end

    subgraph Factory & Ingestion
        E[verity/llm/factory.py<br/>get_llm_client] -->|provider='groq'| B
        E -->|provider='ollama'| C
        E -->|provider='gemini'| D
    end

    subgraph Evaluation Pipeline
        F[C1 Claim Extractor] --> E
        G[C2 Claim Classifier] --> E
        H[C4 Claim-Evidence Matcher] --> E
    end
```

### Provider Matrix

| Dimension | Groq (`GroqClient`) | Ollama (`OllamaClient`) | Gemini (`GeminiClient`) |
| :--- | :--- | :--- | :--- |
| **Role** | **Primary Benchmark Provider** | **Local Controlled Experiments** | **Secondary / Fallback Cloud Provider** |
| **Model** | `openai/gpt-oss-20b` | `qwen3:4b-instruct-2507-q4_K_M` | `gemini-2.0-flash` / `gemini-2.5-flash` |
| **Protocol** | OpenAI-compatible REST API | Ollama native `/api/chat` | Google GenAI SDK (`google-genai`) |
| **Endpoint** | `https://api.groq.com/openai/v1` | `http://localhost:11434` | Google Cloud API |
| **Auth** | Bearer API Key (`GROQ_API_KEY`) | None (Localhost Daemon) | API Key (`GEMINI_API_KEY`) |
| **Format Engine** | `response_format={"type": "json_schema"}` | `format={"type": "object", ...}` | `response_mime_type="application/json"` |
| **Deterministic Seed/Temp** | Temperature = 0.0 | Temperature = 0.0 | Temperature = 0.0 |
| **Default Timeout** | 30.0s | 240.0s | 60.0s |
| **Default Max Retries**| 3 (exponential backoff) | 0 (fail fast on local CPU) | 5 (exponential backoff) |
| **Local Cache Path** | `cache/groq/` | `cache/ollama/` | `cache/gemini/` |

---

## 2. Configuration Inventory

All runtime configuration parameters are governed hierarchically:
1. Defaults in `configs/default.yaml`
2. Strongly-typed validation in `verity/config.py` via Pydantic v2 Settings
3. Environment variable overrides via `.env` / process environment (`LLM__PROVIDER`, `LLM__MODEL`, `GROQ__MODEL`, `OLLAMA__MODEL`, etc.)

### Prediction-Affecting vs. Operational Configuration Split

To guarantee evaluation reproducibility, configuration parameters are formally partitioned into two classes:

```mermaid
flowchart LR
    subgraph Prediction-Affecting [Semantics-Critical - Affects Predictions]
        P1[LLM Provider]
        P2[LLM Model Identifier]
        P3[Generation Temperature]
        P4[Structured Output Schema / Mode]
        P5[Prompt Template Fingerprint C1, C2, C4]
        P6[Benchmark Dataset Checksum]
        P7[Embedding Model & Dimension]
        P8[Local Similarity Threshold]
    end

    subgraph Operational [Infrastructure-Only - No Semantic Effect]
        O1[Request Timeout]
        O2[Max Retry Attempts]
        O3[Rate Limit Delay Seconds]
        O4[Batch Processing Size]
        O5[Database Persistence Enablement]
        O6[Cache Directory Storage Path]
    end
```

- **Rule:** Any alteration to a **Prediction-Affecting** parameter invalidates resume compatibility and produces a distinct configuration fingerprint hash.
- **Rule:** Alterations to **Operational** parameters emit informational warnings or advisories on resume but do not invalidate completed cases.

---

## 3. Fingerprint Design & Dataset Checksum

Every evaluated benchmark record persists a `configuration_fingerprint` capturing full provenance.

### 1. Benchmark Dataset Integrity Checksum
To detect any out-of-band modification to `data/evaluation/benchmark_dataset.jsonl`, `EvaluationRunner` computes a deterministic SHA-256 checksum across the raw dataset bytes:
```python
def get_benchmark_checksum(self) -> str:
    """Compute deterministic SHA-256 checksum of the canonical benchmark dataset."""
    ds_path = Path(self.config.dataset_path)
    if not ds_path.is_file():
        return "unknown"
    try:
        return hashlib.sha256(ds_path.read_bytes()).hexdigest()[:16]
    except Exception:
        return "unknown"
```
- **Active Canonical Benchmark Checksum:** `2721e4c1d37ed9de` (computed from 200 records, 248,367 bytes).

### 2. Prompt Template Fingerprint
To ensure evaluation records cannot be resumed if prompt text has been modified, `EvaluationRunner` computes a combined SHA-256 fingerprint across all three core pipeline system instructions:
$$\text{Prompt Fingerprint} = \text{SHA-256}(\text{C1 Prompt} \parallel \text{"---"} \parallel \text{C2 Prompt} \parallel \text{"---"} \parallel \text{C4 Prompt})[:16]$$
- **Active Prompt Template Fingerprint:** `450b74c204bb7623`.

### 3. Semantic Fingerprint Hash
The `fingerprint_hash` is computed strictly from prediction-affecting fields:
```python
semantic_fp = {
    "provider": provider,
    "model": active_model,
    "temperature": temp,
    "structured_output_mode": structured_mode,
    "prompt_fingerprint": fp["prompt_fingerprint"],
    "benchmark_dataset_checksum": fp["benchmark_dataset_checksum"],
    "embedding_model": fp["embedding_model"],
    "embedding_dimension": fp["embedding_dimension"],
    "search_min_local_threshold": fp["search_min_local_threshold"],
}
fp["fingerprint_hash"] = hashlib.sha256(json.dumps(semantic_fp, sort_keys=True).encode("utf-8")).hexdigest()[:16]
```
This guarantees that changes to infrastructure settings (such as increasing Ollama timeout from 60s to 240s) preserve the semantic fingerprint hash while changes to temperature or model change it.

---

## 4. Resume Compatibility Rules

The resume mechanism in `EvaluationRunner.run_evaluation()` enforces strict semantic compatibility:

```mermaid
flowchart TD
    A[Inspect Output Record on Resume] --> B{Benchmark Split Match?}
    B -- Mismatch --> B_Fail[HARD FAILURE: ValueError<br/>Prevent DEV/TEST Cross-Contamination]
    B -- Match --> C{LLM Provider Match?}
    C -- Mismatch --> C_Fail[HARD FAILURE: ValueError<br/>Strict Prohibition on Mixing Providers]
    C -- Match --> D{LLM Model Match?}
    D -- Mismatch --> D_Fail[HARD FAILURE: ValueError<br/>Strict Prohibition on Mixing Models]
    D -- Match --> E{Dataset Checksum Match?}
    E -- Mismatch --> E_Fail[HARD FAILURE: ValueError<br/>Benchmark Modified During Evaluation]
    E -- Match --> F{Prompt Fingerprint Match?}
    F -- Mismatch --> F_Fail[HARD FAILURE: ValueError<br/>Prompt Instructions Modified]
    F -- Match --> G{Temperature Match?}
    G -- Mismatch --> G_Fail[HARD FAILURE: ValueError<br/>Decoding Stochasticity Mismatch]
    G -- Match --> H{All Subclaims Successful?}
    H -- No (partial/failed) --> I[Exclude from completed_case_ids<br/>Queue for Re-evaluation]
    H -- Yes (clean success) --> J[Deduplicate & Preserve Record<br/>Add to completed_case_ids]
```

### Enforced Resume Invariants (Hard Failures)
1. **Provider Mismatch:** Resuming an output file generated with Groq while running Ollama raises:
   `ValueError: Provider mismatch on resume: output file ... contains record ... evaluated with provider='groq', but active evaluation is configured for provider='ollama'. Combining different providers in a single benchmark run is strictly prohibited.`
2. **Model Mismatch:** Resuming a file generated with `openai/gpt-oss-20b` while running `llama-3.3-70b-versatile` raises:
   `ValueError: Model mismatch on resume: ... Combining different models in a single benchmark run is strictly prohibited.`
3. **Benchmark Checksum Mismatch:** Resuming after modifying benchmark entries raises `ValueError`.
4. **Prompt Fingerprint Mismatch:** Resuming after altering C1, C2, or C4 prompt text raises `ValueError`.
5. **Temperature Mismatch:** Resuming with different decoding temperatures raises `ValueError`.
6. **Operational Variations:** Variations in timeout or retry counts emit informational logger warnings (`logger.warning`) without aborting.

---

## 5. Cache Isolation Findings & Hardening

### The Pre-Audit Cache Vulnerability
Prior to Step 9.2.7.3:
1. `GeminiClient._make_cache_key` omitted `"provider": self.provider`.
2. All three providers (`GeminiClient`, `GroqClient`, `OllamaClient`) omitted `"temperature": self._temperature` from their cache key payload.
3. If an experiment changed `temperature` from `0.0` (deterministic) to `0.7` (sampling), the cache key was identical, returning the cached zero-temperature output without querying the model!
4. If two providers evaluated identical prompts using models with matching names, cache collisions were possible.

### Hardened Unified Cache Key Formulation
All three clients (`gemini_client.py`, `groq_client.py`, `ollama_client.py`) now execute the identical canonical cache key serialization:

$$\text{Cache Key} = \text{SHA-256}\left(\text{JSON}\left(\left\{\text{"provider"}: P, \text{"model"}: M, \text{"temperature"}: T, \dots \text{kwargs}\right\}\right)\right)$$

Where `kwargs` includes:
- `prompt`: User input prompt text.
- `json_mode`: Boolean flag requesting JSON output.
- `response_schema`: Exact JSON Schema dictionary.
- `system_instruction`: System prompt prepended to conversation.
- `extra_params`: Additional provider-specific kwargs.

### Cache Isolation Verification
- **Cross-Provider Isolation:** Groq and Ollama evaluating the exact same prompt with an identical model name generate distinct cache keys because `"provider"` differs.
- **Cross-Model Isolation:** Different model checkpoints generate distinct cache keys.
- **Temperature Invalidation:** Altering temperature invalidates existing cache entries.
- **Prompt Invalidation:** Changing even a single character in prompt text, system instruction, or response schema produces a cache miss.

---

## 6. Atomic-Write Safety & Backup Protection

### The Pre-Audit Data Loss Vulnerability
In Step 9.2.7.2, the resume mechanism purged stale failures by rewriting `out_file` using:
```python
with open(out_file, "w", encoding="utf-8") as f:
    for s_line in successful_records_by_id.values():
        f.write(s_line + "\n")
```
If an OS crash, power failure, or `SIGINT` (Ctrl+C) occurred at the exact moment of opening `out_file`, the OS truncated `out_file` to 0 bytes before writing. **All previously completed cases would be permanently destroyed.**

### Implemented Atomic Write & Backup Recovery Protocol
[`verity/evaluation/eval_runner.py`](file:///d:/Verity%20AI/verity/evaluation/eval_runner.py) now implements a two-stage transaction guard:

```mermaid
sequenceDiagram
    participant Runner as EvaluationRunner
    participant Disk as Filesystem
    participant Bak as out_file.bak
    participant Tmp as out_file.tmp.PID
    participant Out as out_file

    Runner->>Disk: 1. Create safety backup copy
    Disk->>Bak: Copy out_file to out_file.bak
    Runner->>Disk: 2. Open temporary file on same filesystem
    Runner->>Tmp: Write deduplicated successful records
    Runner->>Tmp: Flush buffers (flush())
    Runner->>Tmp: Flush OS disk cache (os.fsync())
    Runner->>Disk: 3. Atomic replace (os.replace)
    Tmp-->>Out: Atomic directory entry swap
    Note over Out: out_file replaced instantaneously
    Note over Bak: .bak preserved as recovery fallback
```

### Safety Guarantees:
1. **Zero-Byte Truncation Elimination:** `out_file` is never opened in write mode directly. Writes occur only into `out_file.tmp.<pid>`.
2. **Crash Resilience:** An interruption during writing leaves `out_file` 100% intact.
3. **Atomic Commit:** `os.replace` is an atomic filesystem operation on POSIX and Windows NTFS.
4. **Automated Recovery:** If `os.replace` encounters an unexpected disk or permission failure, the `except` block catches the exception and restores `out_file` from `out_file.bak`.

---

## 7. Reproducibility Test Results

A dedicated reproducibility test suite was created at [`tests/test_provider_reproducibility.py`](file:///d:/Verity%20AI/tests/test_provider_reproducibility.py):

| Test Case | Description | Result |
| :--- | :--- | :---: |
| `test_resume_provider_mismatch_raises_value_error` | Verifies resume aborts with `ValueError` when provider differs | **PASSED** |
| `test_resume_model_mismatch_raises_value_error` | Verifies resume aborts with `ValueError` when model differs | **PASSED** |
| `test_resume_benchmark_checksum_mismatch_raises_value_error` | Verifies resume aborts when benchmark dataset checksum differs | **PASSED** |
| `test_resume_prompt_fingerprint_mismatch_raises_value_error` | Verifies resume aborts when C1/C2/C4 prompt fingerprint differs | **PASSED** |
| `test_resume_generation_temperature_mismatch_raises_value_error`| Verifies resume aborts when temperature differs | **PASSED** |
| `test_cache_isolation_across_providers` | Verifies distinct cache keys across different providers | **PASSED** |
| `test_cache_isolation_across_models` | Verifies distinct cache keys across different models | **PASSED** |
| `test_cache_invalidation_after_prompt_changes` | Verifies prompt/system instruction changes invalidate cache | **PASSED** |
| `test_atomic_result_file_rewrite_creates_backup` | Verifies `.bak` backup creation and atomic tmp replacement | **PASSED** |
| `test_atomic_rewrite_failure_restores_from_backup` | Verifies recovery from `.bak` when atomic replace fails | **PASSED** |

### Test Suite Execution Output:
```text
pytest tests/test_provider_reproducibility.py -v
======================== 10 passed, 1 warning in 2.21s ========================

pytest tests/test_evaluation_runner.py -q
======================== 32 passed, 1 warning in 4.10s ========================

pytest tests/ -q
================= 1062 passed, 3 skipped, 1 warning in 50.34s =================
```
Zero test failures, zero regressions across all 1,065 collected test items.

---

## 8. Provider Selection Policy

The operational roles and boundaries of the three LLM providers are formally defined as follows:

### 1. Groq (`GroqClient`) — Primary Benchmark Provider
- **Role:** Official reference provider for all published Verity AI benchmark evaluations (100-case DEV, 100-case held-out TEST).
- **Model:** `openai/gpt-oss-20b` (hosted on Groq LPUs).
- **Rationale:** Highest inference speed (sub-second per claim), native JSON Schema enforcement, zero local CPU load.
- **Constraints & Quota Management:**
  - Free-tier rate limits: 30 RPM, 6,000 TPM, 200,000 TPD (Tokens Per Day).
  - Daily quota exhaustion is treated as a clean pause condition: runner immediately halts and flushes state, allowing resume the next day without re-executing completed cases.
  - Recommended batch delay: `--delay 1.0` to avoid transient 429 bursts.

### 2. Ollama (`OllamaClient`) — Local Controlled Experiments
- **Role:** Air-gapped, zero-cost, privacy-preserving, and offline verification experiments.
- **Model:** `qwen3:4b-instruct-2507-q4_K_M` (4-bit quantized, CPU inference).
- **Rationale:** No external API dependency, immune to cloud quota limits or rate limiting.
- **Constraints & Resource Limits:**
  - Inference speed: ~6 tokens/sec on 16 GB RAM CPU.
  - C4 Claim-Evidence Matching requires a 240.0s request timeout with 0 retries to prevent queue pileup.
  - Recommended for targeted scheme pilots or development sampling rather than rapid 100-case sweeps.

### 3. Gemini (`GeminiClient`) — Cloud Fallback Provider
- **Role:** Secondary cloud provider for validation against Gemini family models.
- **Model:** `gemini-2.0-flash` / `gemini-2.5-flash`.
- **Constraints:**
  - Requires valid `GEMINI_API_KEY`.
  - Daily free-tier limits apply.

---

## 9. Remaining Limitations

1. **Git Commit Working Tree Cleanliness:**
   - The runner captures `git rev-parse HEAD`. In a development environment with uncommitted working-tree modifications, the commit hash reflects the latest commit, not the uncommitted diff. The configuration fingerprint hash mitigates this by directly hashing all semantic settings.
2. **Provider Model Aliases:**
   - Cloud providers occasionally alias model strings (e.g. `gemini-2.0-flash` mapping to specific snapshots). The runner records the user-supplied model identifier string; provider server-side snapshot version strings are logged when returned in response headers.
3. **Cross-Machine Hardware Fingerprint:**
   - Hardware metrics (CPU model, RAM) are captured in Ollama pilot diagnostic manifests but omitted from standard result records to keep evaluation records portable and deterministic.

---

## 10. Final Recommendation

With the completion of Step 9.2.7.3:
1. **Benchmark integrity is airtight:** Runs cannot silently mix providers, models, or prompt versions.
2. **Checkpoints are crash-proof:** Atomic writes and `.bak` backups prevent data loss during interruptions.
3. **Cache results are mathematically isolated:** Providers, models, temperatures, and prompts have independent SHA-256 keys.
4. **Policy is codified:** Groq is confirmed as the primary benchmark provider, Ollama as local experimentation, Gemini as fallback.

**Final Verdict:** The Verity AI evaluation system is fully hardened and verified. The system is ready to proceed to benchmark execution.

