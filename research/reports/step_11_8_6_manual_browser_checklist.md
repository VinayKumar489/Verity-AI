# Verity AI — Phase 11.8.6 Manual Browser Demonstration Checklist

1. [ ] Close unnecessary desktop apps so available RAM is **>= 5.0 GB** (`.\scripts\check_verity_ai.ps1`).
2. [ ] Start extended mode with session overrides (`SEARCH__ENABLED=true`, `SEARCH__ASSISTANT_ENABLED=true`, `SEARCH__VERIFICATION_ENABLED=true`) and `.\scripts\start_verity_ai.ps1`.
3. [ ] Open `http://localhost:3000` -> **AI Assistant**, select **Other Government Scheme**, enter `Pradhan Mantri MUDRA Yojana` (`CENTRAL`), check consent, and verify grounded answer + `EXTERNAL_OFFICIAL` badges.
4. [ ] Click **Verify Answer** (or submit the 18-word PMMY Tarun claim) -> confirm HTTP 202 job creation, progress polling, page refresh recovery without duplicate job submission, and completed verdict.
5. [ ] Open **Verification History** & **Evidence Explorer** -> confirm `EXTERNAL_OFFICIAL` badges, `static.pib.gov.in` URL, and `is_external` metadata.
6. [ ] Run `.\scripts\stop_verity_ai.ps1` after demonstration.
