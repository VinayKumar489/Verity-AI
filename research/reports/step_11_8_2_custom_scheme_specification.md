# Step 11.8.2 — Custom Government Scheme Specification

- **Canonical Mode (`LOCAL_C4`):** Exact 5 scheme identifiers unchanged (`PM-KISAN`, `Ayushman Bharat PM-JAY`, `PM Awas Yojana Urban`, `PM Ujjwala Yojana`, `National Scholarship Portal - CSSS`).
- **Custom Mode (`EXTERNAL_OFFICIAL`):** `scheme="OTHER"`, `custom_scheme_name` (2–150 chars, whitespace normalized, rejects URLs, control characters, search operators `site:`, `inurl:`, `filetype:`, quotes, wildcards, and PII).
- **Government Levels:** `CENTRAL` (`state` optional) or `STATE` (`state` required and validated against the 36 official Indian States & Union Territories in `INDIAN_STATES_AND_UTS`).
