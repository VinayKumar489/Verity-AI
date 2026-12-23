# Verity AI — Phase 11.6.3 UI Design & Component Specification

- **Component:** `AiAssistant` (`Frontend/components/ai-assistant.tsx`) integrated into `Frontend/app/page.tsx` (`page === 'AI Assistant'`).
- **Visual Identity:** Reuses Verity AI light slate/indigo theme, `lucide-react` icons, and existing card/badge conventions.
- **Safety & UX:** Renders all generated text and citations via React text nodes (no `dangerouslySetInnerHTML`), validates external URLs strictly for `http://` or `https://`, and clearly discloses independent single-turn Q&A without multi-turn memory.
