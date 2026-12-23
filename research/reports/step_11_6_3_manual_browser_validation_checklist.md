# Verity AI — Phase 11.6.3 Manual Browser Validation Checklist

1. Navigate to **AI Assistant** in sidebar; verify model badge, 5-scheme selector, reference date input, and adaptive suggested questions.
2. Test invalid date (`2024/06/01`) and `<5` char question; verify inline validation disables submit.
3. Submit a valid question (or click suggested question); verify elapsed timer, real stage updates, duplicate-submit prevention, and Cancel wait button.
4. Verify generated response shows `Not Yet Verified`, expandable citations, Copy Answer, disabled `Verify Answer (Phase 11.6.4)` button, and New Chat reset.
5. Verify **HTTP 429** contention message when Verify Answer or another request is active, and verify all other 7 dashboard tabs remain unchanged.
