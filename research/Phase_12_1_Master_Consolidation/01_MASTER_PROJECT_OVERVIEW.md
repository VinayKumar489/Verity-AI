# 01 — Master Project Overview

- **Project Name:** Verity AI (Evidence-Grounded Government Welfare Policy Verification)
- **Research Domain:** Automated Fact Verification, Temporal Information Retrieval, Retrieval-Augmented Generation (RAG), NLP Evaluation.
- **Problem Statement:** LLM-generated answers about public welfare schemes frequently conflate historical amendments, scheme-specific eligibility caps, or unverified claims, leading to harmful misinformation (e.g., presenting superseded rules as current or fabricating benefit amounts).
- **Motivation & Research Gap:** Standard text classifiers ignore official evidence documents and temporal applicability; standalone LLMs hallucinate without citations; basic dense RAG lacks scheme isolation, temporal filtering, phase-aware contradiction handling, and structured claim-level provenance.
- **Proposed System:** Verity AI integrates a multi-stage verification engine (`C1–C4`, `D0–D8`) grounded in official Indian government policy PDFs/HTML portals with a selectable hybrid AI Assistant (`Qwen Local` default offline, `Gemini Cloud` experimental).
- **Scope (5 Schemes):** `PM-KISAN`, `Ayushman Bharat PM-JAY`, `PM Awas Yojana Urban`, `PM Ujjwala Yojana`, `National Scholarship Portal - CSSS`.
- **Six-Class Verdict Taxonomy:** `SUPPORTED`, `CONTRADICTED`, `PARTIALLY_SUPPORTED`, `INSUFFICIENT_EVIDENCE`, `CONFLICTING_EVIDENCE`, `TEMPORALLY_UNDETERMINED`.
- **Intended Users:** Policy researchers, fact-checkers, academic evaluators, and citizens seeking traceable official welfare references (not autonomous eligibility adjudication).
