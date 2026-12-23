# Step 11.7.3 — Before-vs-After Quality Comparison

## CASE A: `"Who is eligible to receive benefits under the PM-KISAN scheme?"` (`PM-KISAN`, `2026-12-21`)

| Dimension | Phase 11.6.6 (`qwen3:4b-instruct-2507-q4_K_M`) | Phase 11.7.3 (`gemini-2.5-flash` + Adaptive Retrieval) |
|---|---|---|
| **Latency** | `160.188s` | `13.199s` (includes 1 transient `503` retry) |
| **Citations Count** | `2` (`PMK_CABINET_2019`, `PMK_HOME`) | `5` (`PMK_CABINET_2019`, `PMK_CABINET_2026`, `PMK_2020_GUIDELINES` x2, `PMK_HOME`) |
| **Structure & Readability** | Single flat paragraph | Direct answer + 2 Markdown headings + bullet points + 2 structured `key_facts` |
| **Covered Aspects** | Landholding farmer families; `01-02-2019` and duplicate-family withholding | Adds family definition (husband, wife, minor children up to 18 yrs, up to 2 ha), Rs. 6,000/yr context, State database fields, and exclusion handling |
| **Remaining Gaps** | Missing family definition & statutory exclusions | Detailed statutory exclusion categories (constitutional posts, income tax payers, Rs. 10,000+ pensioners) still not in top-7 retrieved chunks |
| **Unsupported Assertions** | None observed | None observed; `verification_status="NOT_YET_VERIFIED"` preserved |

## CASE B: `"How much financial assistance is provided annually under PM-KISAN?"` (`PM-KISAN`, `2024-06-01`)

- **Latency:** `1.591s` (`input_tokens=1146`, `output_tokens=371`).
- **Behavior:** `is_concise_factual=True` kept the response concise and grounded in `PMK_CABINET_2019` and `PMK_2020_GUIDELINES` (`Rs. 6,000 per year` in `three equal installments of Rs. 2,000 each`).

## CASE C: `"What benefits does Ayushman Bharat PM-JAY provide?"` (`Ayushman Bharat PM-JAY`, `2024-12-01`)

- **Outcome:** Failed with `AssistantUnavailableError` (`503 UNAVAILABLE`) after 1 bounded retry (`5.133s`).
- **Honest Assessment:** Demonstrates that bounded retry and no-silent-fallback protections behave as designed, while highlighting that `gemini-2.5-flash` can still experience transient `503` high-demand unavailability.
