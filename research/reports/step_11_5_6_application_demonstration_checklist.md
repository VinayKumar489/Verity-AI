# Verity AI — Application Demonstration Checklist

1. Run `powershell -ExecutionPolicy Bypass -File scripts\start_verity_ai.ps1`.
2. Open `http://localhost:3000` and verify Overview shows `OK`, `HEALTHY`, `Profile O0 · Ollama ready`.
3. For instant genuine demonstration, open **Verification History** and inspect saved runs from Phase 11.5.6 (`step-11-5-6-live-1`, `-2`, `-3`, or `27d76238-b112-4226-94cc-000a7f68027a`).
4. For live verification, submit a single-claim PM-KISAN or PMUY query and expect ~2.5–4.5 minutes on CPU while watching real stage updates.
5. Stop cleanly after demo via `powershell -ExecutionPolicy Bypass -File scripts\stop_verity_ai.ps1`.
