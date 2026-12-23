# Verity AI — Phase 11.6.5 Manual Browser Validation Checklist

1. Start services via `powershell -ExecutionPolicy Bypass -File scripts\start_verity_ai.ps1 -OpenBrowser`.
2. Confirm **Overview** displays `OK`, `HEALTHY`, `Profile O0 · Ollama ready`.
3. Open **AI Assistant**: test scheme/date selection, suggested questions, Live Test A, expandable Citation `[0]`, **Copy Answer**, and **New Chat**.
4. Click **Verify Answer** on a `COMPLETED` response: confirm prefill, preserved original question banner, no auto-submit, real stage polling, and saved run in **Verification History** and **Evidence Explorer**.
5. Confirm conversation preservation when returning to **AI Assistant** and `HTTP 429` contention message if submitting while busy.
