# Step 11.3 — Manual Browser Application Test Checklist

Start the local stack using [step_11_2_application_startup_guide.md](file:///d:/Verity%20AI/docs/project/step_11_2_application_startup_guide.md), then open `http://localhost:3000`:

1. **Overview:** Confirm `API Server Status: OK`, `Database Status: HEALTHY`, `Persisted Verification Runs` matches PostgreSQL, `C4 Knowledge Corpus: 1,114 chunks`, and recent runs list `PM-KISAN` (`e40c670f-c76e-4896-b137-7d90079e8d91`).
2. **Verify Answer — Validation:** Enter `<5` characters (button stays disabled + length hint); enter `01-02-2024` in Reference Date (ISO format error shown).
3. **Verify Answer — Live Submission:** Select `PM-KISAN`, enter a single-condition claim, click `Verify answer`, confirm button disables, elapsed timer (`mm:ss`) increments, and report renders verdict badge, evidence excerpts, official source links, and responsible-use notice.
4. **AI Assistant:** Confirm `Deferred Feature` badge and notice are shown with no simulated AI response.
5. **Verification History:** Click `e40c670f-c76e-4896-b137-7d90079e8d91` and confirm input answer and persisted claims render.
6. **Evidence Explorer:** Select the run and confirm 5 persisted evidence passages and official links render.
7. **Government Sources:** Confirm 5 schemes, 19 registered sources, and 14 indexed documents are listed.
8. **Analytics:** Confirm DEV vs. Held-Out TEST (`33.0%` B7 accuracy) table is separated from live persisted run count.
9. **Settings & Responsive Layout:** Adjust timeout/persist checkbox; resize viewport to mobile width and test hamburger navigation.
