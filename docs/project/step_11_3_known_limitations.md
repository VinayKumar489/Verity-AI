# Step 11.3 — Known Limitations

1. **Hardware & Latency:** CPU-only `qwen3:4b-instruct-2507-q4_K_M` on 15.68 GB RAM took `441.12s` for a 1-claim verification and reduced available RAM to `0.54 GB` (`96.8%` used). Run one Uvicorn worker (`asyncio.Lock` is process-local) and avoid heavy background apps during demos.
2. **Client Cancellation:** Clicking `Cancel wait` in the UI aborts the browser `fetch` request only; the server-side Ollama call runs until completion or its 480s timeout.
3. **Automated Browser Coverage:** Chrome DevTools / Playwright was unavailable in this environment; interactive browser clicking requires completing [step_11_3_application_test_checklist.md](file:///d:/Verity%20AI/docs/project/step_11_3_application_test_checklist.md).
4. **Scientific Performance:** Selected C4 achieved `33%` accuracy (`26.22%` macro F1) on the 100-claim held-out TEST set. It is an experimental academic prototype, not an authoritative welfare eligibility service.
5. **Deferred Features:** `AI Assistant` (open-ended answer generation) is deferred/unavailable. Transitive `shadcn` CLI advisories remain in the lockfile but are not imported at runtime.
6. **Offline Research Supplement:** The Linear SVM (`B4`) `decision_function` ROC/PR supplement remains deferred to final paper preparation.
