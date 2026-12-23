# Verity AI — Final Demonstration Guide (Phase 11.6.5)

1. Run `powershell -ExecutionPolicy Bypass -File scripts\start_verity_ai.ps1`.
2. Show **Overview** (`O0` active, PostgreSQL & Ollama healthy) and **Analytics** (Phase 10.7 `O0` DEV `61.00%` / TEST `33.00%`).
3. For instant demonstration of persisted results, open **Verification History** and inspect saved run `29271723-166b-41a2-9c9a-642c29e8ddc9` (PM-KISAN `SUPPORTED`, 3 claims) and **Evidence Explorer**.
4. For live demonstration, submit a PM-KISAN question in **AI Assistant** (~72s CPU), inspect the citation, and hand off to **Verify Answer** (~5–8 min CPU).
5. Stop cleanly with `powershell -ExecutionPolicy Bypass -File scripts\stop_verity_ai.ps1`.
