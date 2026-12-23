# Step 11.8.3 — Custom Scheme UI Specification

- **Component:** `Frontend/components/government-scheme-selector.tsx` (reused in both AI Assistant and Verify Answer).
- **Options:** 5 canonical schemes (`LOCAL_C4`) + `Other Government Scheme (External Official Search)` (`EXTERNAL_OFFICIAL`).
- **Fields Revealed for `OTHER`:** Custom scheme name (2–150 chars, URL/control-char/search-operator validation via `validateCustomSchemeNameClient`), Government level (`CENTRAL`/`STATE`), State/UT alphabetical dropdown (all 36 official Indian States/UTs when `STATE`), server availability indicator, and explicit consent checkbox.
