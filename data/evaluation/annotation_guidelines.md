# Verity AI – Benchmark Annotation Guidelines

## 1. Overview and Purpose

The Verity AI Gold Standard Benchmark Dataset provides an empirical ground truth for evaluating evidence-aware verification systems against official Indian government scheme documentation.

This document defines standard operating procedures and decision rules for human annotators, reviewers, and automated consistency validators.

---

## 2. Canonical Scheme Taxonomy

All claims must belong to one of the five canonical schemes:

1. **PM-KISAN** (*Pradhan Mantri Kisan Samman Nidhi*)
2. **Ayushman Bharat PM-JAY** (*Ayushman Bharat Pradhan Mantri Jan Arogya Yojana*)
3. **PM Awas Yojana Urban** (*Housing for All - Urban Mission, PMAY-U 1.0 & 2.0*)
4. **PM Ujjwala Yojana** (*Pradhan Mantri Ujjwala Yojana, PMUY 1.0 & 2.0*)
5. **National Scholarship Portal - CSSS** (*Central Sector Scheme of Scholarship for College and University Students, PM-USP*)

Any claim referencing aliases (e.g., `pmkisan`, `pmjay`, `pmay-u`, `pmuy`, `nsp-csss`) is automatically normalized to its canonical name by the Pydantic schema validator.

---

## 3. Decision Category Assignment Rules

Annotators must assign exactly one of the six canonical D8 decision categories based strictly on authoritative corpus evidence:

### 3.1 `SUPPORTED`
- **Definition:** The claim is directly confirmed by official government evidence.
- **Criteria:**
  - Every substantive factual assertion in the claim (amounts, eligibility, dates, administrative rules) is backed by an excerpted quote.
  - No logical leap, extrapolation, or unmentioned assumption is required.
- **Example:** `"Under PM-KISAN, eligible landholder farmer families receive Rs. 6,000 per year payable in three equal installments."`

### 3.2 `CONTRADICTED`
- **Definition:** The claim directly conflicts with or is refutable by official government evidence.
- **Criteria:**
  - Official text explicitly establishes an alternate or conflicting fact (e.g., scheme amount, qualifying age, income ceiling).
  - An absolute exclusion applies where the claim asserts entitlement.
- **Example:** `"PM-KISAN annual financial benefit is Rs. 12,000 disbursed in six bi-monthly installments."` (Refuted by official Rs. 6,000 / 3 installments).

### 3.3 `PARTIALLY_SUPPORTED`
- **Definition:** The claim contains multiple factual propositions where at least one clause is verified by evidence, but another clause is unverified, false, or exaggerated.
- **Criteria:**
  - Annotator must identify which component is verified and which is unsupported or false in `annotation_rationale`.
- **Example:** `"PM-KISAN pays Rs. 6,000 annually to eligible farmers, and also provides a free crop insurance policy without any premium."` (Cash benefit supported; crop insurance is ungrounded / PMFBY).

### 3.4 `INSUFFICIENT_EVIDENCE`
- **Definition:** The official corpus contains no factual basis to verify or refute the claim.
- **Criteria:**
  - The claim pertains to details completely unmentioned in scheme guidelines, manuals, or Cabinet releases (e.g. electric scooter subsidies, free diamond pens).
  - Out-of-scope policies or unreleased operational specifications.
- **Example:** `"PM-KISAN reimburses solar pump installation costs up to 90 percent for all enrolled farmer families."` (Handled under PM-KUSUM, unmentioned in PM-KISAN corpus).

### 3.5 `CONFLICTING_EVIDENCE`
- **Definition:** Multiple official documents within the corpus present diverging, superseded, or evolving rules without a clear singular reconciliation.
- **Criteria:**
  - Two distinct official sources offer contradictory guidelines (e.g., 2021 PMAY-U vs. 2024 PMAY-U 2.0 income brackets; or 2019 CSSS guidelines vs. 2025-26 PM-USP FAQs).
  - Annotators must cite passages from both diverging documents.
- **Example:** `"The definition of Middle Income Group under PMAY-U shifted between 2021 and 2024 guidelines, narrowing from up to Rs. 18 lakh to a cap of Rs. 9 lakh."`

### 3.6 `TEMPORALLY_UNDETERMINED`
- **Definition:** The claim is evaluated against a historical `reference_date` at which the policy action, Cabinet approval, or revision had not yet taken place.
- **Criteria:**
  - The claim is factually true in contemporary policy, but as of the specified `reference_date`, it was not yet approved or enacted.
- **Example:** `"The Union Cabinet approved the continuation of PM-KISAN up to 2030-31 with a financial outlay of Rs. 3.15 lakh crore."` evaluated with `reference_date="2024-01-01"` (Cabinet approval occurred on 31 July 2026).

---

## 4. Ground-Truth Evidence Traceability & Quotations

Each benchmark claim (except `INSUFFICIENT_EVIDENCE`) must link to one or more `GoldEvidencePassage` objects:

1. **`source_id`**: Must match an existing, valid row in `data/sources.csv` (e.g., `PMK_2020_GUIDELINES`, `PMJAY_CABINET_2024`, `PMAYU_2024_GUIDELINES`, `PMUY_FAQ`, `CSSS_FAQ_2025_26`).
2. **`page_number`**: Must be a 1-based integer within the physical page range of the document recorded in `KNOWN_SOURCE_PAGES`. For single-page web captures, use `page_number=1`.
3. **`passage_quote`**: Must contain a verbatim excerpt from the document text of at least 10 non-whitespace characters.
4. **`published_date` & `effective_date`**: Use ISO-8601 `YYYY-MM-DD` syntax. If the exact day is unstated in official text, use `YYYY-MM-01` or `YYYY-01-01`.

---

## 5. Review Lifecycle & Annotation Status

Every record must have an `annotation_status`:

- `REVIEWED`: Verified and approved by human domain experts.
- `PENDING_REVIEW`: Structured proposal with candidate gold passages awaiting review.
- `FLAGGED_AMBIGUOUS`: Flagged due to policy phrasing ambiguity or disputed interpretations.
- `UNASSIGNED`: Ingested claim text before category labeling.

---

## 6. Evaluation Split Strategy (Preventing Data Leakage)

To avoid claim-level leakage across partitions:
- **Partition By Provision Topic**: Specific sub-topics are kept entirely within either `DEV` or `TEST`.
  - For example, in PM-KISAN: Core benefit amount and landholding expansion claims are assigned to `DEV`; Exclusion criteria and Cabinet 2026 continuation claims are assigned to `TEST`.
  - Paraphrased or near-duplicate claims must never cross partition boundaries.
- **Target Distribution**: 100 DEV claims (20 per scheme) and 100 TEST claims (20 per scheme).

---

## 7. Quality Assurance Checklist

Before finalizing any benchmark dataset revision:
1. `case_id` uniqueness check (zero duplicate identifiers).
2. Near-duplicate threshold (< 90% character similarity across distinct records).
3. Full validation pass with `BenchmarkValidator.validate(records)` yielding zero errors.
4. Companion CSV exported and synchronized with `benchmark_dataset.jsonl`.

