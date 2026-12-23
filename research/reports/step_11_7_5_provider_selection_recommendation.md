# Step 11.7.5 — Provider Selection Recommendation

## Recommendation: Keep `ollama` (`qwen3:4b-instruct-2507-q4_K_M`) as Backend Default; Retain `gemini-2.5-flash` as Selectable Cloud Option

| Criterion | Gemini Cloud (`gemini-2.5-flash`) | Qwen Local (`qwen3:4b-instruct-2507-q4_K_M`) |
|---|---|---|
| **Answer Quality & Structure** | Superior: structured sections, clearer qualification (`Q_A` PM-JAY distinguished 70+ top-up vs general cover) | Fair: flat paragraph, conflated 70+ rule with general eligibility on `Q_A` |
| **Latency** | Fast when available (`18.5s` on `Q_A`, `1.6s–13.2s` in 11.7.3) | Slow on CPU (`81.0s–96.4s`) |
| **Availability** | **Unstable under peak demand:** `503 UNAVAILABLE` failed `2/5` live runs (`CASE_C` 11.7.3, `Q_B` 11.7.5) | **100% available offline** (0 provider failures) |
| **Privacy & Offline** | Requires internet + PII guard | Fully offline, zero external data egress |

**Conclusion:** Do **not** promote `gemini-2.5-flash` to `default_provider` yet due to its observed `503 UNAVAILABLE` rate (`40%` failure across 5 uncached live runs). Keep `ollama` as the reliable offline default and `gemini` as the selectable cloud option with explicit Retry / Switch controls.
