# Verity AI — Phase 11.6.3 Conversation State & Progress Specification

- **Session-Local State:** `turns: AssistantTurn[]` retains per-turn `question`, `scheme`, `referenceDateInput`, `response`, and `error`. Cleared via **New Chat** when idle.
- **Progress Polling:** Starts on submission, polls `/api/v1/assistant/progress/{client_request_id}` every 2s for real backend stages (`Request accepted`, `Official evidence retrieval`, `Temporal and source validation`, `Answer generation`, `Citation validation`, `Completed`, `Failed`), and cleans up intervals + `AbortController` on completion, error, or unmount. Zero fake percentages or ETAs.
