# Step 11.7.4 — Structured Response Rendering Specification

## 1. Structured JSON Rendering (`StructuredJsonView`)

When `response.structured_answer` is present (Gemini Cloud):
- Renders `direct_answer` as the lead summary paragraph.
- Renders `key_facts` as a compact 2-column grid with inline `[i]` citation badges.
- Renders only non-empty `sections` (`heading`, `paragraphs`, `bullets` with inline `[i]` citation badges).
- Renders `evidence_limitations` and temporal `warnings` in a dedicated amber disclosure banner.
- Uses safe React JSX rendering with zero `dangerouslySetInnerHTML`.

## 2. Backward-Compatible Fallback (`MarkdownFallbackView`)

When `response.structured_answer` is `null` (local Ollama or legacy responses), `MarkdownFallbackView` safely renders headings, bold spans, and ordered/unordered lists from `response.generated_answer`.
