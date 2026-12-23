# Step 11.4 — Verity AI User Manual

1. **Starting & Opening:** Run `powershell -ExecutionPolicy Bypass -File scripts\start_verity_ai.ps1 -OpenBrowser` and wait for `http://localhost:3000`.
2. **Overview:** Check `API Server Status` (`OK`), `Database Status` (`HEALTHY`), persisted run count, and C4 corpus status (`1,114 chunks`).
3. **Verifying a Claim (`Verify Answer`):**
   - Select one of the 5 supported schemes (`PM-KISAN`, `Ayushman Bharat PM-JAY`, `PM Awas Yojana Urban`, `PM Ujjwala Yojana`, `National Scholarship Portal - CSSS`) or leave on `Auto-detect`.
   - Optionally enter a `YYYY-MM-DD` Reference Date.
   - Enter at least 5 characters in the Answer field and click **Verify answer**.
   - Local CPU inference may take several minutes; the elapsed timer (`mm:ss`) tracks wait time. Clicking **Cancel wait** aborts the browser request only.
4. **Reading Results:** Inspect the overall verdict badge (`SUPPORTED`, `CONTRADICTED`, `PARTIALLY_SUPPORTED`, `INSUFFICIENT_EVIDENCE`, `CONFLICTING_EVIDENCE`, `TEMPORALLY_UNDETERMINED`, or `UNKNOWN`), claim-level explanations, retrieved official excerpts, and `Official source` links. Retrieval similarity scores are not calibrated probabilities.
5. **History & Evidence (`Verification History`, `Evidence Explorer`):** Browse persisted PostgreSQL runs, click any run to inspect its claims, and view retrieved passages in Evidence Explorer.
6. **Government Sources, Analytics & Settings:** View the C4 source inventory, inspect audited DEV vs. TEST research metrics, or adjust client timeout / persistence settings.
7. **Stopping Safely:** Run `powershell -ExecutionPolicy Bypass -File scripts\stop_verity_ai.ps1`.
