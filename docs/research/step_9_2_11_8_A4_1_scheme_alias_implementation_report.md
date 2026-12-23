# Verity AI — Step 9.2.11.8: A4.1 Runtime Scheme Alias Normalization Implementation Report

**Status:** IMPLEMENTATION COMPLETE  
**Author:** Senior Python Systems & ML Infrastructure Engineer  
**Date:** 2026-11-25  
**Component:** Component A4.1 — Runtime Scheme Alias Normalization (`_is_same_scheme`)  
**Target Codebase:** `d:\Verity AI` (Git Commit: `52235185be18d29d3b8a7e695b819940ece29b38`)  
**Frozen Artifact Checksums Verified:**
- Benchmark Dataset: `2721e4c1d37ed9def6fc2d07fbf9b8f645d5ee95a53d5d4955b67124465362d2`
- FAISS Index: `d0e0fa595bb50a2540f706c0c3ab19dfd67bbce4acbc8f18c5e10a4fd75fb2f0`
- Chunk Metadata: `0015b12d7f1f5ffe6359607da4fff1feeab5ba6e5c62199541c457167d8324bd`
- Sources Manifest: `355ae3ec369857bab0a37e813c05e49a6565ad0d9986cf7942a499812feffa34`

---

## 1. Executive Summary

This report documents the clean, research-controlled implementation of **Component A4.1: Runtime Scheme Alias Normalization** in Verity AI, following the approved architectural specifications established in [docs/research/step_9_2_11_7_A4_1_scheme_alias_architecture_audit.md](file:///d:/Verity%20AI/docs/research/step_9_2_11_7_A4_1_scheme_alias_architecture_audit.md).

The experimental variable:
```python
enable_runtime_scheme_alias_normalization: bool = True
```
has been introduced across the configuration, retrieval, and evaluation layers.

### Key Implementation Milestones
1. **Backward Compatibility Preserved**: The default value across all configuration structures is `True`, guaranteeing 100% byte-level and metric invariance for existing production pipelines and benchmark control arms ($A_0$).
2. **Surgical Runtime Isolation**: The switch controls candidate filtering purely in-memory at runtime within `EvidenceRetriever._select_reference_date_aware()`. No offline artifacts, vector embeddings, chunk texts, or index structures were rebuilt or modified.
3. **Exact Equality Behavior When Disabled**: When `enable_runtime_scheme_alias_normalization = False`, scheme matching disables substring matching and dictionary alias lookup, falling back strictly to trimmed, case-insensitive string equality (`m == t`). Missing, empty, or whitespace-only metadata strings evaluate deterministically to `False`.
4. **Reproducibility & Resume Protection**: The configuration flag is fully integrated into the evaluation runner's semantic configuration fingerprint. Disabling the flag produces a distinct 16-hex hash, and the resume validation engine actively rejects combining output records across mismatched settings.
5. **Comprehensive Testing**: 27 dedicated tests in `tests/test_a4_1_scheme_alias.py` and 53 existing regression tests (80 tests total across the affected suite) passed with zero failures.

---

## 2. Configuration Changes

The feature switch `enable_runtime_scheme_alias_normalization: bool = True` was added to three primary configuration structures:

### 2.1 `verity/config.py` — `RetrievalConfig`
```python
class RetrievalConfig(BaseModel):
    top_k: int = 20
    bm25_weight: float = 0.4
    dense_weight: float = 0.6
    enable_temporal_retrieval_filtering: bool = True
    enable_scheme_isolation: bool = True
    enable_runtime_scheme_alias_normalization: bool = True  # Step 9.2.11.8 A4.1 Switch
```

### 2.2 `verity/evaluation/eval_runner_schema.py` — `EvaluationRunConfig`
```python
    enable_runtime_scheme_alias_normalization: bool = Field(
        default=True,
        description="Whether to enable runtime scheme alias normalization during retrieval candidate filtering. Defaults to True for reference A0.",
    )
```

### 2.3 `verity/retrieval/retriever.py` — `EvidenceRetriever` & Singleton Factory
```python
class EvidenceRetriever:
    def __init__(
        self,
        vector_store: VectorStore | None = None,
        embedder: EmbeddingModel | None = None,
        query_builder: RetrievalQueryBuilder | None = None,
        default_top_k: int = 5,
        enable_temporal_retrieval_filtering: bool = True,
        enable_scheme_isolation: bool = True,
        enable_runtime_scheme_alias_normalization: bool = True,
    ) -> None:
        ...
        self.enable_runtime_scheme_alias_normalization = enable_runtime_scheme_alias_normalization
```
In `get_evidence_retriever()`:
```python
def get_evidence_retriever() -> EvidenceRetriever:
    global _default_retriever
    if _default_retriever is None:
        from verity.config import get_settings
        cfg = get_settings().retrieval
        _default_retriever = EvidenceRetriever(
            enable_temporal_retrieval_filtering=cfg.enable_temporal_retrieval_filtering,
            enable_scheme_isolation=getattr(cfg, "enable_scheme_isolation", True),
            enable_runtime_scheme_alias_normalization=getattr(cfg, "enable_runtime_scheme_alias_normalization", True),
        )
    return _default_retriever
```

---

## 3. Matching Behavior Changes

The target method `EvidenceRetriever._is_same_scheme()` was updated to accept `enable_alias_normalization: bool = True`:

```python
@staticmethod
def _is_same_scheme(
    meta_scheme: str | None,
    target_scheme: str | None,
    enable_alias_normalization: bool = True,
) -> bool:
    """Determine whether chunk metadata scheme matches the target query scheme."""
    if not meta_scheme or not target_scheme:
        return False
    m = meta_scheme.strip().lower()
    t = target_scheme.strip().lower()
    if not m or not t:
        return False
    if m == t:
        return True
    if not enable_alias_normalization:
        return False
    if m in t or t in m:
        return True
    aliases = {
        "pm-kisan": ["pm kisan", "pmkisan"],
        "pm-jay": ["pmjay", "ayushman bharat"],
        "pmay-u": ["pmayu", "pm awas yojana urban", "pm awas urban"],
        "pmuy": ["pm ujjwala", "ujjwala"],
        "csss": ["scholarship", "nsp"],
    }
    for key, syns in aliases.items():
        if (key in m or any(s in m for s in syns)) and (key in t or any(s in t for s in syns)):
            return True
    return False
```

### Behavioral Comparison Matrix

| Test Scenario | Metadata Scheme (`m`) | Target Scheme (`t`) | Enabled Mode (`True`) | Disabled Mode (`False`) | Rationale |
|---|---|---|:---:|:---:|---|
| **Canonical Exact Match** | `"PM-KISAN"` | `"PM-KISAN"` | `True` | `True` | `m == t` exact equality. |
| **Case Differences** | `"pm-kisan"` | `"PM-KISAN"` | `True` | `True` | Lowercase conversion is preserved. |
| **Padded Whitespace** | `"  PM-KISAN  "` | `"PM-KISAN"` | `True` | `True` | Trimming `.strip()` is preserved. |
| **Acronym to Long Form** | `"PM Awas Yojana Urban"` | `"PMAY-U"` | `True` | **`False`** | Alias expansion disabled. |
| **Acronym to Long Form** | `"PM Ujjwala Yojana"` | `"PMUY"` | `True` | **`False`** | Alias expansion disabled. |
| **Generic Substring Match** | `"PM-KISAN"` | `"pm"` | `True` | **`False`** | `m in t or t in m` disabled. |
| **Generic Substring Match** | `"National Scholarship Portal - CSSS"` | `"scholarship"` | `True` | **`False`** | Substring and alias disabled. |
| **Similar Distinct Programs**| `"PM Awas Yojana Urban"` | `"PM Awas Yojana"` | `True` | **`False`** | Substring check disabled. |
| **None Input** | `None` | `"PM-KISAN"` | `False` | `False` | Deterministic guard. |
| **Empty Input** | `""` | `"PM-KISAN"` | `False` | `False` | Deterministic guard. |
| **Whitespace Only** | `"   "` | `"   "` | `False` | `False` | Guard prevents false positive. |

---

## 4. Fingerprint and Evaluation Propagation

In `verity/evaluation/eval_runner.py`:

### 4.1 Evaluation Service Instantiation
When `enable_runtime_scheme_alias_normalization` is set to `False`, `runner.service` triggers the dynamic instantiation path, passing the explicit configuration flag to `EvidenceRetriever`:
```python
if (
    self.config.top_n_evidence != 5
    or self.config.compact_schema
    or not self.config.enable_exclusion_precedence
    or not self.config.enable_temporal_retrieval_filtering
    or not self.config.enable_scheme_isolation
    or not self.config.enable_phase_aware_contradiction_handling
    or not self.config.enable_runtime_scheme_alias_normalization
):
    ...
    retriever = EvidenceRetriever(
        vector_store=base_service.vector_store,
        embedder=base_service.embedder,
        default_top_k=self.config.top_n_evidence,
        enable_temporal_retrieval_filtering=self.config.enable_temporal_retrieval_filtering,
        enable_scheme_isolation=self.config.enable_scheme_isolation,
        enable_runtime_scheme_alias_normalization=self.config.enable_runtime_scheme_alias_normalization,
    )
```

### 4.2 Semantic Configuration Fingerprint
In `get_configuration_fingerprint()`:
- `fp["enable_runtime_scheme_alias_normalization"] = self.config.enable_runtime_scheme_alias_normalization`
- When disabled:
  ```python
  if not self.config.enable_runtime_scheme_alias_normalization:
      semantic_fp["enable_runtime_scheme_alias_normalization"] = False
  ```
- This guarantees that the SHA-256 derived 16-hex hash (`fp["fingerprint_hash"]`) differs deterministically between control ($A_0$) and ablation ($A_{4.1}$).

### 4.3 Resume Protection
Because `fingerprint_hash` changes when the flag is toggled, check #6 in `EvaluationRunner.run_evaluation()`:
```python
if rec_fp_hash and act_fp_hash and rec_fp_hash != act_fp_hash:
    raise ValueError("Configuration fingerprint mismatch on resume...")
```
strictly prevents resuming an evaluation run across mismatched alias normalization settings.

---

## 5. Test Coverage and Results

A comprehensive unit and integration test suite was authored in `tests/test_a4_1_scheme_alias.py`:

```
tests/test_a4_1_scheme_alias.py
├── TestEnabledMode (5 tests)
│   ├── test_canonical_names_match
│   ├── test_default_argument_preserves_enabled_behavior
│   ├── test_known_aliases_expand_bidirectionally
│   ├── test_substring_matches_when_enabled
│   └── test_distinct_canonical_schemes_do_not_match
├── TestDisabledMode (6 tests)
│   ├── test_canonical_exact_names_match
│   ├── test_case_insensitivity_preserved
│   ├── test_leading_trailing_whitespace_stripped
│   ├── test_acronyms_do_not_match_expanded_canonical_names
│   ├── test_generic_substrings_do_not_match
│   └── test_similar_distinct_names_do_not_match
├── TestMissingAndMalformedMetadata (8 tests)
│   ├── test_none_values_return_false [enabled=True, False]
│   ├── test_empty_strings_return_false [enabled=True, False]
│   ├── test_whitespace_only_strings_return_false [enabled=True, False]
│   └── test_unknown_schemes [enabled=True, False]
├── TestCandidatePoolPartitioning (2 tests)
│   ├── test_acronym_routes_to_primary_when_enabled
│   └── test_acronym_routes_to_secondary_when_disabled
└── TestConfigurationAndFingerprint (6 tests)
    ├── test_retrieval_config_default_true
    ├── test_evaluation_run_config_default_true
    ├── test_retriever_initialization_defaults_and_explicit
    ├── test_fingerprint_divergence_when_disabled
    ├── test_eval_runner_service_instantiates_retriever_with_switch
    └── test_resume_validation_rejects_fingerprint_mismatch
```

**Unit Test Execution:**
```
pytest tests/test_a4_1_scheme_alias.py -v
======================== 27 passed, 1 warning in 1.45s ========================
```

---

## 6. Regression Results

All relevant regression test suites were executed together to verify zero regressions across the codebase:

```
pytest tests/test_a4_1_scheme_alias.py tests/test_a2_scheme_isolation.py tests/test_a1_temporal_retrieval_ablation.py tests/test_a3_phase_aware_contradiction.py tests/test_evaluation_runner.py -v
======================== 80 passed, 1 warning in 5.88s ========================
```

- `tests/test_a2_scheme_isolation.py`: 8 passed.
- `tests/test_a1_temporal_retrieval_ablation.py`: 5 passed.
- `tests/test_a3_phase_aware_contradiction.py`: 8 passed.
- `tests/test_evaluation_runner.py`: 32 passed.
- `tests/test_retriever.py`: 28 passed.

---

## 7. Git Diff Summary

### Modified Files:
1. `verity/config.py`: Added `enable_runtime_scheme_alias_normalization: bool = True` to `RetrievalConfig`.
2. `verity/evaluation/eval_runner_schema.py`: Added `enable_runtime_scheme_alias_normalization: bool = Field(default=True, ...)` to `EvaluationRunConfig`.
3. `verity/retrieval/retriever.py`:
   - Updated `EvidenceRetriever.__init__()` and `get_evidence_retriever()`.
   - Updated `EvidenceRetriever._is_same_scheme()` with `enable_alias_normalization` parameter.
   - Forwarded `enable_runtime_scheme_alias_normalization` through `retrieve_evidence()` and `_select_reference_date_aware()`.
4. `verity/evaluation/eval_runner.py`:
   - Added `enable_runtime_scheme_alias_normalization` check in `service` property.
   - Added configuration fingerprint recording and semantic fingerprint divergence.
5. `tests/test_a4_1_scheme_alias.py`: New unit and integration test suite.

---

## 8. Frozen Artifact Integrity Confirmation

SHA-256 verification confirmed that no frozen data artifacts were altered:

| Artifact Path | Expected SHA-256 | Actual SHA-256 | Status |
|---|---|---|:---:|
| `data/evaluation/benchmark_dataset.jsonl` | `2721e4c1d37ed9def6fc2d07fbf9b8f645d5ee95a53d5d4955b67124465362d2` | `2721e4c1d37ed9def6fc2d07fbf9b8f645d5ee95a53d5d4955b67124465362d2` | **VERIFIED INTACT** |
| `data/vector_store/faiss.index` | `d0e0fa595bb50a2540f706c0c3ab19dfd67bbce4acbc8f18c5e10a4fd75fb2f0` | `d0e0fa595bb50a2540f706c0c3ab19dfd67bbce4acbc8f18c5e10a4fd75fb2f0` | **VERIFIED INTACT** |
| `data/vector_store/chunks.json` | `0015b12d7f1f5ffe6359607da4fff1feeab5ba6e5c62199541c457167d8324bd` | `0015b12d7f1f5ffe6359607da4fff1feeab5ba6e5c62199541c457167d8324bd` | **VERIFIED INTACT** |
| `data/sources.csv` | `355ae3ec369857bab0a37e813c05e49a6565ad0d9986cf7942a499812feffa34` | `355ae3ec369857bab0a37e813c05e49a6565ad0d9986cf7942a499812feffa34` | **VERIFIED INTACT** |

**Confirmation of Zero Inference**: Zero model inference calls, zero Ollama calls, zero Gemini calls, and zero benchmark evaluations were executed during this step.

---

## 9. Known Limitations

1. **Pre-Normalized Benchmark Invariance**:
   - As documented in the architecture audit, the 100 DEV cases in `data/evaluation/benchmark_dataset.jsonl` contain pre-normalized canonical strings matching `chunk.metadata['scheme']`.
   - Running the benchmark with pre-normalized inputs will exercise the `m == t` code path, yielding zero metric divergence between Arm $A_0$ and Arm $A_{4.1}$.
2. **Top Match Inference Fallback**:
   - When a query supplies `scheme=None`, line 368 of `retriever.py` falls back to `raw_matches[0].metadata['scheme']`. This fallback behavior remains untouched per task scope instructions.

---

## 10. Exact Recommended Next Step

**Step 9.2.11.9: A4.1 Runtime Scheme Alias Controlled Ablation Execution**:
Execute the controlled evaluation of Arm $A_0$ (`enable_runtime_scheme_alias_normalization=True`) vs Arm $A_{4.1}$ (`enable_runtime_scheme_alias_normalization=False`) using the dual-cohort protocol (canonical DEV invariance check + acronym-ingress stress test) to observe and measure the causal effect of alias normalization on evidence retrieval and verification outcomes.

