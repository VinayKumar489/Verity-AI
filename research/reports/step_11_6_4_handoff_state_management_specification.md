# Verity AI — Phase 11.6.4 Handoff State Management Specification

- **Conversation Preservation:** `assistantTurns: AssistantTurn[]` is lifted to `Page` in `Frontend/app/page.tsx` so switching between **AI Assistant** and **Verify Answer** never discards session-local turns.
- **Single-Shot Prefill Guard:** `LiveVerification` tracks `appliedEventKeyRef` so each `handoffDraft.eventKey` populates `answer`, `scheme`, `referenceDate`, `localNote`, and `sourceQuestion` exactly once, preventing stale overwrites of manual edits.
- **Reset Safety:** **New Chat** clears `assistantTurns` and calls `onClearHandoff()` to clear `handoffDraft`.
