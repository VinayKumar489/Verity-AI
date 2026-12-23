# Verity AI — Application User Manual (Phase 11.6.5)

## Startup & Shutdown
- Start: `powershell -ExecutionPolicy Bypass -File scripts\start_verity_ai.ps1`
- Check: `powershell -ExecutionPolicy Bypass -File scripts\check_verity_ai.ps1`
- Stop: `powershell -ExecutionPolicy Bypass -File scripts\stop_verity_ai.ps1`

## AI Assistant Workflow
1. Open **AI Assistant** at `http://localhost:3000`.
2. Select one of the 5 canonical schemes and an optional `YYYY-MM-DD` reference date.
3. Ask a question (each turn is independent without multi-turn memory; generation takes ~1–1.5 min on CPU).
4. Review the `Not Yet Verified` answer and expandable official citations.
5. Click **Verify Answer** to prefill **Verify Answer**, review/edit if desired, and click **Verify answer** to run full C1–C4 and D0–D8 verification (~4–8 min on CPU) and persist to PostgreSQL.
