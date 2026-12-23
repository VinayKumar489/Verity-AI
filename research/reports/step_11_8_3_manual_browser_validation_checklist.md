# Step 11.8.3 — Manual Browser Validation Checklist

1. Confirm all 5 canonical schemes remain selectable and display `LOCAL_C4` mode (external search disabled).
2. Select **Other Government Scheme** in AI Assistant; verify custom scheme name, `CENTRAL`/`STATE` selector, 36-State/UT dropdown (when `STATE`), server availability indicator, and unchecked consent checkbox appear.
3. Verify invalid scheme names (URLs, control chars, `site:`) show inline validation errors and disable submission.
4. Verify consent resets when changing scheme, level, state, or answer text, and is never persisted after reload.
5. Verify adaptive suggested questions update when typing a valid custom scheme name (e.g., `PM Vishwakarma`).
6. Verify **Settings** shows separate sections for **Claim Verification (Canonical O0)**, **AI Assistant Hybrid Providers**, and **External Government Search — Tavily**.
7. Verify **Evidence Explorer** displays `"Official Web Evidence"` vs `"Local C4 Evidence"` badges cleanly on desktop and mobile viewports.
8. Verify **Verify Answer** handoff from an external answer preserves custom scheme metadata, leaves consent unchecked, and displays `EXTERNAL_OFFICIAL · EXT-OFFICIAL-V1` instead of `C4 Local`.
