# Step 11.7.4 — AI Assistant Provider Selection Specification

## 1. Selectable Providers

- **Gemini Cloud (`provider="gemini"`):**
  - Displays actual configured model from `GET /api/v1/health/runtime` (`gemini-2.5-flash`).
  - Marked **Experimental · Internet Required**.
  - Displays cloud-processing privacy notice prohibiting Aadhaar, bank, or personal identifiers.
- **Qwen Local (`provider="ollama"`):**
  - Displays actual configured model (`qwen3:4b-instruct-2507-q4_K_M`).
  - Marked **Offline Capable** and notes CPU-only runtime (15.68 GB RAM).
  - Remains the backend default (`Settings.assistant.default_provider = "ollama"`).

## 2. Persistence & Safety Rules

- Only non-sensitive preference (`"gemini"` or `"ollama"`) is stored in `window.localStorage` under `verity.assistant.provider`.
- No API keys or credentials are ever sent to or stored in the frontend.
- Failed requests never silently fall back between providers; explicit **Retry** and **Switch & Retry** controls are shown.
