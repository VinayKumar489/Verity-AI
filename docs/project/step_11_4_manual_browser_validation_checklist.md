# Step 11.4 — Manual Browser Validation Checklist

*Status: **PENDING** (automated browser interaction was unavailable; execute manually after starting `scripts\start_verity_ai.ps1` and opening `http://localhost:3000`).*

| # | Section | Check | Status |
|---|---|---|---|
| 1 | Overview | API `OK`, Database `HEALTHY`, persisted run count, `1,114 chunks` C4 corpus, recent runs | PENDING |
| 2 | Verify Answer | `<5` char validation, invalid ISO date (`01-02-2024`) rejection, scheme dropdown (5 schemes) | PENDING |
| 3 | Verify Answer | Live submission: button disabled, elapsed timer (`mm:ss`), verdict badge, official evidence, source link, responsible-use notice | PENDING |
| 4 | AI Assistant | `Deferred Feature` badge and notice; no simulated AI responses | PENDING |
| 5 | Verification History | Inspect saved run `e40c670f-c76e-4896-b137-7d90079e8d91`, input answer, and claims | PENDING |
| 6 | Evidence Explorer | Select persisted run and inspect official evidence excerpts and URLs | PENDING |
| 7 | Government Sources | 5 schemes, 19 registered sources, 14 indexed docs | PENDING |
| 8 | Analytics | Audited DEV vs. Held-Out TEST (`33.0%` B7) table separated from live run count | PENDING |
| 9 | Settings & Mobile | Timeout/persist controls; mobile hamburger menu and contrast check | PENDING |

**Pending Screenshots:** Overview, Verify Answer (input + completed report), Verification History detail, Evidence Explorer, Analytics.
