# 08 — Final Dataset and Knowledge Corpus

## 1. Frozen Local Knowledge Base (`C4`)
- **Registered Sources (`data/sources.csv`):** `19` official sources across `5` Indian Central welfare schemes (`PM-KISAN`, `Ayushman Bharat PM-JAY`, `PM Awas Yojana Urban`, `PM Ujjwala Yojana`, `National Scholarship Portal - CSSS`).
- **Indexed Documents:** `14` official PDFs/HTML documents.
- **Total Chunks (`data/vector_store/chunks.json`):** `1,114` chunks (`chunk_size=512`, `chunk_overlap=64`).
- **Vector Index (`data/vector_store/faiss.index`):** FAISS `IndexFlatIP`, `384`-dimensional normalized embeddings (`intfloat/multilingual-e5-small`).
- **Integrity:** Preserved completely unchanged; external Tavily documents never enter the frozen C4 index.

## 2. Evaluation Benchmarks (Separate from Corpus)
- **DEV (`data/evaluation/benchmark_dataset.jsonl`):** `N=100` claims (`4` active gold classes: `SUPPORTED`, `CONTRADICTED`, `INSUFFICIENT_EVIDENCE`, `TEMPORALLY_UNDETERMINED`).
- **Held-Out TEST:** `N=100` claims (`6` gold classes, `20` per scheme). Strictly held out until Phase 10.6; individual TEST records are never accessed or modified in Phase 12.
- **Experimental C5 Corpus (Rejected for Freeze):** `1,274` chunks (`25` docs, `30` sources); `K1` DEV accuracy `55%` vs `61%` for `C4`. Preserved as historical experiment only.
