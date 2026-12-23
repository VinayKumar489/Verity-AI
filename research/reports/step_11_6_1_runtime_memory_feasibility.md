# Verity AI — Phase 11.6.1 Runtime & Memory Feasibility Analysis

- **Host Hardware:** Intel Core i5-1235U, 15.68 GB physical RAM, CPU-only inference (`OLLAMA_MODELS=D:\AI_Models\Ollama`).
- **Zero Additional Model Footprint:** By reusing `get_verification_service().llm_client`, `embedder`, and `vector_store`, the AI Assistant adds **0 MB** of new model weights to RAM (retaining Qwen3-4B ~2.5 GB + E5-small + DeBERTa NLI).
- **Single LLM Call Budget:** Exactly **1 LLM call** per generated answer (`max_output_tokens=512` candidate budget, `top_k=3` passages, `temperature=0.0`).
- **Concurrency Safety:** Sharing a single `asyncio.Lock` between `/api/v1/verify` and `/api/v1/assistant/generate` prevents concurrent CPU thrashing or OOM paging.
- **Latency Expectation:** Actual end-to-end generation latency will be measured during Phase 11.6.2 live validation (no unmeasured latency promises made here).
