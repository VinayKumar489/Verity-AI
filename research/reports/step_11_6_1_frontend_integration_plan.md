# Verity AI — Phase 11.6.1 Frontend Integration Plan

1. **New Component (`Frontend/components/ai-assistant.tsx`):**
   - Preserves existing Tailwind + lucide-react Verity AI design.
   - Controls: Canonical 5-scheme selector, optional ISO `reference_date` input (`isValidIsoDate`), suggested questions per scheme, question input + Generate button, New Chat / Clear Conversation button.
   - Session-local independent Q&A list (explicitly states each question is answered independently from official evidence without multi-turn memory).
   - Displays: generated answer, `Not yet verified` badge, expandable official citations (`title`, `source_url`, `published_date`, `effective_date`, `excerpt`), **Copy Answer** button, **Verify Answer** button, real stage progress + elapsed timer, explicit error banner, and responsible-use notice.
2. **One-Click Handoff (`Frontend/components/live-verification.tsx` & `Frontend/app/page.tsx`):**
   - Add optional `initialDraft?: { answer: string; scheme: string; referenceDate: string } | null` prop to `LiveVerification` so clicking **Verify Answer** populates the existing verification form and switches to `'Verify Answer'` without duplicating the verification pipeline.
3. **API Client (`Frontend/lib/api.ts`):**
   - Add `generateAssistantAnswer()` and `fetchAssistantProgress()` with abort/timeout handling.
