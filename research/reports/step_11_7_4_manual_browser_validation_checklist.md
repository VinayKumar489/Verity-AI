# Step 11.7.4 — Manual Browser Validation Checklist

1. **Overview & Settings:** Confirm Overview and Settings distinguish **Claim Verification (Canonical O0, `qwen3:4b-instruct-2507-q4_K_M`, `ecc66bcea2705ef7`)** from **AI Assistant Hybrid Providers (Gemini Cloud `gemini-2.5-flash` vs Qwen Local `qwen3:4b-instruct-2507-q4_K_M`)**.
2. **Provider Selection Persistence:** Select **Gemini Cloud**, reload the page, and verify `verity.assistant.provider` restores `gemini` without exposing any API key in `localStorage` or network responses.
3. **Structured Generation (Gemini Cloud):** Submit `"Who is eligible to receive benefits under the PM-KISAN scheme?"` with `PM-KISAN` and verify real stage polling, elapsed timer, `Not Yet Verified` badge, `direct_answer`, `key_facts`, structured `sections`, inline `[i]` badges, expandable `CitationCard`s, and safe `https://` source links.
4. **Offline / Local Fallback Test (Manual):** Switch to **Qwen Local**, submit `"How much financial assistance is provided annually under PM-KISAN?"`, and verify Markdown fallback rendering.
5. **Error & Retry Flow:** Trigger an error (e.g., PII input or unavailable provider) and verify user-friendly error message, zero silent fallback, and working **Retry** / **Switch & Retry** buttons.
6. **Copy & Verify Handoff:** Click **Copy Answer** and **Verify Answer**; confirm `Verify Answer` navigates with clean plain-text claim content, `scheme`, and `reference_date`, and waits for explicit user submission.
