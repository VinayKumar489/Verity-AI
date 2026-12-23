# Verity AI — Phase 11.7.1 Frontend Integration Plan

- **Provider Selector (`Frontend/components/ai-assistant.tsx`):** Add a clean provider toggle/select (`Gemini Cloud (Primary)` vs `Local Ollama (Offline)`), defaulting to `gemini`, plus a clear cloud-processing privacy notice when `gemini` is active.
- **API Client (`Frontend/lib/api.ts`):** Add optional `provider?: 'gemini' | 'ollama'` to `AssistantGenerateRequest` and display actual `provider` + `model_identifier` returned by the backend on every response card.
- **Preserved Workflows:** Keep expandable citations, Copy Answer, one-click Verify Answer handoff (`toPlainVerificationText` -> `LiveVerification` under `O0`), `Not Yet Verified` badge, real stage polling, and New Chat unchanged.
