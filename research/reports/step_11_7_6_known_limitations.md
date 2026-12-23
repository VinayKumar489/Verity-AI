# Step 11.7.6 — Known Limitations

1. **Gemini Cloud Transient `503 UNAVAILABLE`:** Observed during peak demand (`max_retries=1` enforced; explicit Retry and Switch to Qwen Local buttons provided).
2. **CPU-Only Multi-Claim Verification Latency:** Local `qwen3:4b-instruct-2507-q4_K_M` verification takes ~200s for 1 claim and ~1424s uncached for 10 claims on Intel Core i5-1235U; HTTP 202 background jobs prevent browser timeouts, but single-worker sequential execution remains.
3. **In-Flight Interruptions:** If the FastAPI process restarts mid-job, `VerifyJobManager` marks the job `INTERRUPTED`; in-flight synchronous inference cannot resume mid-claim.
4. **C2 Classification Batch Fallback:** Multi-claim C2 classification may return `None` with the UI warning `"Claim classification was partially or fully unavailable."` without blocking D8 verdicts.
5. **Canonical O0 Benchmark Performance:** Preserved at `61%` DEV accuracy and `33%` held-out TEST accuracy.
