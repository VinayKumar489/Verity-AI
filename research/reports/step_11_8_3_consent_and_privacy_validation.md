# Step 11.8.3 — Consent and Privacy Validation

- Consent checkbox (`"I consent to external web search for this request."`) is **unchecked by default**.
- Consent is **never** persisted in `localStorage`.
- Consent resets automatically whenever scheme, custom scheme name, government level, state, retrieval mode, or answer text changes, and after every submitted operation.
- External search consent is kept separate from Gemini Cloud provider notices.
- `LOCAL_C4` requests never transmit stale custom scheme fields or consent flags.
