# Verity AI — Phase 11.8.9 Live Validation Protocol

1. Ensure host RAM >= 5.0 GB free (`.\scripts\check_verity_ai.ps1`).
2. Start extended mode:
   ```powershell
   $env:SEARCH__ENABLED = "true"
   $env:SEARCH__ASSISTANT_ENABLED = "true"
   $env:SEARCH__VERIFICATION_ENABLED = "true"
   .\scripts\start_verity_ai.ps1
   ```
3. Submit the MUDRA claim (`scheme="OTHER"`, `custom_scheme_name="Pradhan Mantri MUDRA Yojana"`, `government_level="CENTRAL"`, `retrieval_mode="EXTERNAL_OFFICIAL"`, `enable_external_search=true`, `external_search_consent=true`) via `POST /api/v1/verify/jobs`.
4. Confirm:
   - `retrieval_mode = "EXTERNAL_OFFICIAL"`, `runtime_profile = "EXT-OFFICIAL-V1"`, `custom_scheme_name = "Pradhan Mantri MUDRA Yojana"`.
   - `external_search_attempted = true` (Tavily called once, `0` local C4 chunks, `0` PMAY-U/PM-JAY/PMUY passages).
   - UI renders `Pradhan Mantri MUDRA Yojana` and `EXTERNAL_OFFICIAL · EXT-OFFICIAL-V1`.
5. Stop services cleanly via `.\scripts\stop_verity_ai.ps1`.
