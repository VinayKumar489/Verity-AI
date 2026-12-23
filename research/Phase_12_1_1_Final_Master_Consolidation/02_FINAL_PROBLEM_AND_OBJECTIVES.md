# 02 — Final Problem Statement, Motivation, and Research Objectives

## Problem Statement
Large Language Models (LLMs) frequently hallucinate benefit amounts, eligibility thresholds, and outdated policy versions when answering citizen queries about public welfare schemes. Standard RAG pipelines often retrieve cross-scheme or superseded passages and lack deterministic numerical, temporal, and provenance verification.

## Motivation
Public welfare misinformation carries high financial and social harm. A reliable verification system must abstain or flag contradictions rather than issuing high-confidence false `SUPPORTED` claims, while remaining deployable on modest local hardware.

## Research Objectives
1. Design a claim-by-claim, evidence-grounded verification pipeline (`C1–C4`, `D0–D8`) integrating dense retrieval, cross-encoder NLI, numerical consistency, temporal applicability, source authority, and provenance validation.
2. Evaluate `Verity AI (B7)` against traditional ML (`B1–B4`), standalone LLM (`B5`), and Standard RAG (`B6`) on `DEV (N=100)` and held-out `TEST (N=100)`.
3. Quantify architectural ablation impact (`A1–A4.2`) and bounded optimization/corpus expansion (`O0–O3`, `K1`).
4. Deliver a full-stack application (`Next.js` + `FastAPI` + `PostgreSQL`) with a Hybrid AI Assistant (`Ollama`/`Gemini`) and isolated external official-source verification (`EXT-OFFICIAL-V1`).

## Research Questions
- **RQ1:** Does scheme-isolated, temporally filtered multi-stage verification reduce false `SUPPORTED` errors compared to TF-IDF classifiers and Standard RAG?
- **RQ2:** How do temporal filtering (`A1`), scheme isolation (`A2`), phase-aware contradiction handling (`A3`), alias normalization (`A4.1`), and metadata fallback (`A4.2`) contribute to DEV performance?
- **RQ3:** What is the generalization gap between `DEV` and `6`-class held-out `TEST` on a `4B` local model?
