# 22 — Master Academic Writing Guidelines

1. **Always separate `DEV` (`N=100`, 4 gold classes) and `TEST` (`N=100`, 6 gold classes).**
2. **Never claim Verity AI wins every metric.** Report `B3` (`56%` TEST accuracy), `B6` (`40%`), `B7` (`33%`), and `B5` (`27%`) transparently alongside `B7`'s low false-`SUPPORTED` count (`2`).
3. **Use exact statistical framing:** Report exact two-sided McNemar p-values (`P1: p=0.3915`, `P2: p=0.3368`) and Newcombe Method 10 95% CIs; never imply non-significance equals equivalence.
4. **Separate research benchmark (`O0`, Qwen3-4B) from post-benchmark application features (`Gemini Cloud` assistant, HTTP `202` background jobs).**
5. **Label decision strength accurately** as an internal heuristic aggregation score, not a calibrated probability.
6. **Avoid unsupported claims** such as "eliminates hallucinations", "15× safer", or "production-ready".
7. **Always reference official government URLs** from `data/sources.csv` and mark third-party ML/LLM citations for final bibliographic verification before submission.
