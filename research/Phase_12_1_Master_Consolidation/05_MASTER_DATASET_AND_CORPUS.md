# 05 — Master Dataset and Official Evidence Corpus

## 1. Frozen C4 Official Evidence Corpus (Retrieval Corpus)
- **Inventory:** `19` registered sources in `data/sources.csv`, `14` indexed documents, `1,114` chunks (`data/vector_store/chunks.json`), `384`-dim embeddings (`intfloat/multilingual-e5-small`), FAISS `IndexFlatIP` (`data/vector_store/faiss.index`).
- **Schemes (5):** `PM-KISAN`, `Ayushman Bharat PM-JAY`, `PM Awas Yojana Urban`, `PM Ujjwala Yojana`, `National Scholarship Portal - CSSS`.
- **Authority Tiers:** Official government PDFs and HTML portals (all Tier 1 in `data/sources.csv`, including `pmkisan.gov.in`, `pib.gov.in`, `pmjay.gov.in`, `pmay-urban.gov.in`, `pmuy.gov.in`, `education.gov.in`, `scholarships.gov.in`).
- **Known Corpus Limitation:** `PMK_CABINET_2019` (`effective_date=2019-05-31`) bundles Chunk 3 from the Feb 23, 2019 press release (`Release ID: 1566056`) alongside the May 31, 2019 extension. Mitigated at the assistant layer via `_ASSISTANT_CHUNK_POLICY_OVERLAY` (`v11.7.6`) without altering the frozen corpus. `PMJAY_OPERATION_MANUAL_2022` was skipped during collection because the official URL returned a blank page.

## 2. Evaluation Benchmark (Separate from Retrieval Corpus)
*Source: `research/Verity_AI_Research_Evaluation/01_Dataset_Analysis/dataset_class_distribution.csv`.*

| Verdict Class | DEV (N=100) | TEST (N=100) | Combined (N=200) |
|---|---:|---:|---:|
| `SUPPORTED` | 54 | 47 | 101 |
| `CONTRADICTED` | 31 | 27 | 58 |
| `PARTIALLY_SUPPORTED` | 6 | 6 | 12 |
| `INSUFFICIENT_EVIDENCE` | 9 | 11 | 20 |
| `CONFLICTING_EVIDENCE` | 0 | 5 | 5 |
| `TEMPORALLY_UNDETERMINED` | 0 | 4 | 4 |

- **Asymmetry Note:** `DEV` contains `4` active gold classes (`CONFLICTING_EVIDENCE` and `TEMPORALLY_UNDETERMINED` absent); `TEST` contains all `6` gold classes (`20` claims per scheme).
