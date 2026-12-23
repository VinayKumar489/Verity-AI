# Step 11.4 — Known Limitations

1. **CPU Inference Latency & RAM Pressure:** On 15.68 GB RAM (CPU-only `qwen3:4b-instruct-2507-q4_K_M`), a 1-claim live verification took `441.12s` and reduced available RAM from `2.81 GB` to `0.54 GB` (`96.8%` used). Close unnecessary desktop apps before live demos and keep Uvicorn at `--workers 1`.
2. **Interactive vs. Decoupled Architecture:** The interactive API uses the single-process `VerificationService` singleton; it does not implement the batch 3-process decoupled runner (`scripts/run_step_10_5_4_2_decoupled.py`).
3. **Browser Cancellation:** Clicking `Cancel wait` aborts the browser `fetch` only; the server-side Ollama call finishes or times out (`480s`).
4. **Pending Manual Browser Validation:** Automated browser clicking was unavailable; [step_11_4_manual_browser_validation_checklist.md](file:///d:/Verity%20AI/docs/project/step_11_4_manual_browser_validation_checklist.md) remains `PENDING` user execution.
5. **Experimental Accuracy:** Held-out TEST accuracy is `33.0%` (`N=100`). Verity AI is an academic prototype, not a production welfare eligibility service.
6. **Deferred Features & Lockfile Advisories:** `AI Assistant` is deferred/unavailable; transitive `shadcn` CLI advisories in `pnpm-lock.yaml` are not imported at runtime.
