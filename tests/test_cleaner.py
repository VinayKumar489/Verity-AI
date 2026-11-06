"""
tests/test_cleaner.py
~~~~~~~~~~~~~~~~~~~~~
Pytest suite for B2 – Text Cleaning and Normalization
(verity/ingestion/cleaner.py).

Coverage
--------
1.  Unicode NFC normalization.
2.  Non-breaking space normalisation.
3.  Multiple space collapsing.
4.  Excessive blank-line collapsing.
5.  Leading / trailing whitespace removal.
6.  Control-character removal.
7.  Preservation of tabs and newlines.
8.  Preservation of Indian currency symbols (₹, Rs.).
9.  Preservation of dates and numerical values.
10. Preservation of negations and policy punctuation.
11. Cleaning multiple pages via clean_document.
12. Preservation of original page numbers.
13. Preservation of file path and file type.
14. Input document is not mutated.
15. Empty text handling.
16. Invalid / edge-case inputs.
17. Exports reachable via verity.ingestion package.
"""
from __future__ import annotations

import unicodedata
from pathlib import Path

import pytest

from verity.ingestion.cleaner import (
    clean_document,
    clean_text,
    normalize_unicode,
    normalize_whitespace,
    remove_control_characters,
)
from verity.ingestion.loader import LoadedDocument, PageContent


# ═══════════════════════════════════════════════════════════════════════════════
# Helper
# ═══════════════════════════════════════════════════════════════════════════════

def _doc(*texts: str) -> LoadedDocument:
    """Build a LoadedDocument from a sequence of page texts (1-based)."""
    pages = [PageContent(page_number=i + 1, text=t) for i, t in enumerate(texts)]
    return LoadedDocument(file_path=Path("test.pdf"), file_type="pdf", pages=pages)


# ═══════════════════════════════════════════════════════════════════════════════
# 1. normalize_unicode
# ═══════════════════════════════════════════════════════════════════════════════

class TestNormalizeUnicode:
    def test_nfc_composes_decomposed_e(self) -> None:
        """NFD 'é' (e + combining acute) must become NFC 'é' (precomposed)."""
        nfd = "e\u0301"           # e followed by combining acute accent
        nfc = "\u00e9"            # é precomposed
        assert len(nfd) == 2      # sanity: NFD is two code points
        result = normalize_unicode(nfd)
        assert result == nfc
        assert unicodedata.is_normalized("NFC", result)

    def test_already_nfc_unchanged(self) -> None:
        text = "PM-KISAN provides ₹6,000 per year."
        assert normalize_unicode(text) == text

    def test_preserves_rupee_symbol(self) -> None:
        text = "Amount: ₹6,000"
        assert "₹" in normalize_unicode(text)

    def test_preserves_devanagari(self) -> None:
        text = "प्रधानमंत्री किसान सम्मान निधि"
        result = normalize_unicode(text)
        assert "किसान" in result

    def test_preserves_ascii_digits(self) -> None:
        text = "31 March 2026"
        assert normalize_unicode(text) == text

    def test_empty_string(self) -> None:
        assert normalize_unicode("") == ""

    def test_idempotent(self) -> None:
        """Applying NFC twice must yield the same result."""
        text = "Scheme benefit: ₹1,500 per month"
        once = normalize_unicode(text)
        twice = normalize_unicode(once)
        assert once == twice


# ═══════════════════════════════════════════════════════════════════════════════
# 2. remove_control_characters
# ═══════════════════════════════════════════════════════════════════════════════

class TestRemoveControlCharacters:
    def test_removes_null_byte(self) -> None:
        text = "hello\x00world"
        assert "\x00" not in remove_control_characters(text)
        assert "helloworld" == remove_control_characters(text)

    def test_removes_carriage_return(self) -> None:
        """\\r (CR) is a Cc control character and must be stripped."""
        text = "line one\r\nline two"
        result = remove_control_characters(text)
        assert "\r" not in result
        # \n must remain
        assert "\n" in result

    def test_removes_bell_and_backspace(self) -> None:
        text = "data\x07\x08here"
        result = remove_control_characters(text)
        assert "\x07" not in result
        assert "\x08" not in result
        assert "datahere" == result

    def test_removes_soft_hyphen(self) -> None:
        """U+00AD SOFT HYPHEN is Cf – must be removed."""
        text = "eligi\u00adble"
        result = remove_control_characters(text)
        assert "\u00ad" not in result
        assert "eligible" == result

    def test_removes_zero_width_space(self) -> None:
        """U+200B ZERO WIDTH SPACE is Cf – must be removed."""
        text = "PM\u200bKISAN"
        result = remove_control_characters(text)
        assert "\u200b" not in result
        assert "PMKISAN" == result

    def test_removes_bom(self) -> None:
        """U+FEFF BOM (when not at start, it's Cf) – must be removed."""
        text = "intro\ufefftext"
        result = remove_control_characters(text)
        assert "\ufeff" not in result

    def test_preserves_newline(self) -> None:
        text = "line one\nline two"
        result = remove_control_characters(text)
        assert "\n" in result
        assert result == text

    def test_preserves_tab(self) -> None:
        text = "col1\tcol2\tcol3"
        result = remove_control_characters(text)
        assert "\t" in result
        assert result == text

    def test_preserves_rupee_symbol(self) -> None:
        text = "Benefit: ₹300 per month"
        assert "₹" in remove_control_characters(text)
        assert "300" in remove_control_characters(text)

    def test_preserves_all_printable_ascii(self) -> None:
        text = "Rs. 300 per refill; not eligible (age < 70)."
        assert remove_control_characters(text) == text

    def test_empty_string(self) -> None:
        assert remove_control_characters("") == ""

    def test_string_with_only_control_chars(self) -> None:
        text = "\x00\x01\x02\x03"
        assert remove_control_characters(text) == ""


# ═══════════════════════════════════════════════════════════════════════════════
# 3. normalize_whitespace
# ═══════════════════════════════════════════════════════════════════════════════

class TestNormalizeWhitespace:
    def test_replaces_non_breaking_space(self) -> None:
        text = "Rs.\u00a0300"       # non-breaking space between Rs. and 300
        result = normalize_whitespace(text)
        assert "\u00a0" not in result
        assert "Rs. 300" == result

    def test_replaces_narrow_non_breaking_space(self) -> None:
        text = "31\u202fMarch\u202f2026"
        result = normalize_whitespace(text)
        assert "\u202f" not in result
        assert "31 March 2026" == result

    def test_collapses_multiple_spaces(self) -> None:
        assert normalize_whitespace("hello   world") == "hello world"

    def test_collapses_mixed_spaces(self) -> None:
        """Several regular spaces should collapse to one."""
        text = "scheme    benefit    amount"
        assert normalize_whitespace(text) == "scheme benefit amount"

    def test_strips_leading_whitespace(self) -> None:
        assert normalize_whitespace("   hello") == "hello"

    def test_strips_trailing_whitespace(self) -> None:
        assert normalize_whitespace("hello   ") == "hello"

    def test_strips_both_ends(self) -> None:
        assert normalize_whitespace("   hello world   ") == "hello world"

    def test_collapses_three_blank_lines_to_two(self) -> None:
        text = "para one\n\n\npara two"
        result = normalize_whitespace(text)
        assert result == "para one\n\npara two"

    def test_collapses_many_blank_lines_to_two(self) -> None:
        text = "section A\n\n\n\n\nsection B"
        result = normalize_whitespace(text)
        assert "\n\n\n" not in result
        assert "section A\n\nsection B" == result

    def test_preserves_single_blank_line(self) -> None:
        """One blank line (paragraph separator) must not be collapsed."""
        text = "paragraph one\n\nparagraph two"
        assert normalize_whitespace(text) == text

    def test_preserves_single_newline(self) -> None:
        text = "line one\nline two"
        assert normalize_whitespace(text) == text

    def test_preserves_factual_numbers(self) -> None:
        text = "  ₹6,000  per year  "
        result = normalize_whitespace(text)
        assert "₹6,000" in result
        assert "per year" in result

    def test_empty_string(self) -> None:
        assert normalize_whitespace("") == ""

    def test_only_spaces(self) -> None:
        assert normalize_whitespace("     ") == ""

    def test_only_newlines(self) -> None:
        """Four newlines should collapse to two, then strip to empty."""
        result = normalize_whitespace("\n\n\n\n")
        # After collapsing to \n\n and stripping, should be empty
        assert result == ""


# ═══════════════════════════════════════════════════════════════════════════════
# 4. clean_text – pipeline integration
# ═══════════════════════════════════════════════════════════════════════════════

class TestCleanText:
    def test_basic_clean(self) -> None:
        text = "  PM-KISAN   provides   ₹6,000 per year.  "
        result = clean_text(text)
        assert result == "PM-KISAN provides ₹6,000 per year."

    def test_pipeline_order_unicode_then_control_then_space(self) -> None:
        """Combined: NFD char + control char + extra spaces."""
        # NFD e + combining acute + null byte + extra spaces
        raw = "e\u0301\x00  hello"
        result = clean_text(raw)
        # NFD → NFC → é; null removed; spaces collapsed
        assert result == "\u00e9 hello"

    # ── Factual preservation ───────────────────────────────────────────────────

    def test_preserves_rupee_symbol(self) -> None:
        assert "₹6,000" in clean_text("Benefit: ₹6,000 per year")

    def test_preserves_rs_abbreviation(self) -> None:
        assert "Rs. 300" in clean_text("Cost: Rs. 300 per refill")

    def test_preserves_date(self) -> None:
        assert "31 March 2026" in clean_text("Deadline: 31 March 2026")

    def test_preserves_age_condition(self) -> None:
        assert "70 years and above" in clean_text("70 years and above")

    def test_preserves_negation_not(self) -> None:
        result = clean_text("Farmers who are not eligible for the scheme.")
        assert "not eligible" in result

    def test_preserves_negation_never(self) -> None:
        result = clean_text("Subsidies are never granted retroactively.")
        assert "never granted" in result

    def test_preserves_negation_unless(self) -> None:
        result = clean_text("Payments are withheld unless the KYC is complete.")
        assert "unless" in result

    def test_preserves_negation_no(self) -> None:
        result = clean_text("No duplicate beneficiary is allowed.")
        assert "No duplicate" in result

    def test_preserves_policy_punctuation_colon(self) -> None:
        result = clean_text("Eligibility: annual income below ₹2,00,000")
        assert "Eligibility:" in result

    def test_preserves_policy_punctuation_semicolon(self) -> None:
        result = clean_text("Category A; Category B; Category C")
        assert "Category A; Category B" in result

    def test_preserves_parentheses(self) -> None:
        result = clean_text("Pradhan Mantri Awas Yojana (Urban)")
        assert "(Urban)" in result

    def test_preserves_numerical_amounts(self) -> None:
        result = clean_text("Subsidy of ₹2,00,000 for each beneficiary")
        assert "₹2,00,000" in result

    def test_removes_control_chars(self) -> None:
        result = clean_text("hello\x00\x01world")
        assert "\x00" not in result
        assert "\x01" not in result
        assert "helloworld" == result

    def test_removes_non_breaking_space(self) -> None:
        result = clean_text("Rs.\u00a0300")
        assert "\u00a0" not in result
        assert "Rs. 300" == result

    def test_collapses_blank_lines(self) -> None:
        raw = "Para A\n\n\n\nPara B"
        result = clean_text(raw)
        assert "\n\n\n" not in result
        assert "Para A" in result
        assert "Para B" in result

    def test_empty_string(self) -> None:
        assert clean_text("") == ""

    def test_whitespace_only(self) -> None:
        assert clean_text("    \n   \n   ") == ""

    def test_idempotent(self) -> None:
        """Cleaning already-clean text must return the same string."""
        text = "PM-KISAN provides ₹6,000 per year to small farmers."
        assert clean_text(clean_text(text)) == clean_text(text)


# ═══════════════════════════════════════════════════════════════════════════════
# 5. clean_document – document-level
# ═══════════════════════════════════════════════════════════════════════════════

class TestCleanDocument:
    def test_returns_new_document(self) -> None:
        """clean_document must return a *different* object, not mutate input."""
        original = _doc("  hello  world  ")
        cleaned = clean_document(original)
        assert cleaned is not original

    def test_input_document_unchanged(self) -> None:
        """Original document pages must not be modified."""
        original_text = "  hello   world  \n\n\n extra blank  "
        doc = _doc(original_text)
        _ = clean_document(doc)
        # The original page text must still be the unmodified version
        assert doc.pages[0].text == original_text

    def test_cleans_single_page(self) -> None:
        doc = _doc("  PM-KISAN   provides   ₹6,000  ")
        result = clean_document(doc)
        assert len(result.pages) == 1
        assert result.pages[0].text == "PM-KISAN provides ₹6,000"

    def test_cleans_multiple_pages(self) -> None:
        doc = _doc(
            "  Page one content.  ",
            "Page   two   content.\n\n\nExtra blank.",
            "  Page three.  ",
        )
        result = clean_document(doc)
        assert len(result.pages) == 3
        assert result.pages[0].text == "Page one content."
        assert "\n\n\n" not in result.pages[1].text
        assert result.pages[2].text == "Page three."

    def test_preserves_page_numbers(self) -> None:
        doc = _doc("First page.", "Second page.", "Third page.")
        result = clean_document(doc)
        assert [p.page_number for p in result.pages] == [1, 2, 3]

    def test_preserves_file_path(self) -> None:
        path = Path("/data/raw/pm_kisan/guidelines.pdf")
        doc = LoadedDocument(
            file_path=path,
            file_type="pdf",
            pages=[PageContent(page_number=1, text="  content  ")],
        )
        result = clean_document(doc)
        assert result.file_path == path

    def test_preserves_file_type(self) -> None:
        doc = LoadedDocument(
            file_path=Path("x.html"),
            file_type="html",
            pages=[PageContent(page_number=1, text="  content  ")],
        )
        result = clean_document(doc)
        assert result.file_type == "html"

    def test_drops_pages_empty_after_cleaning(self) -> None:
        """A page that becomes empty after cleaning should be dropped."""
        doc = _doc("Real content.", "\x00\x01\x02")
        result = clean_document(doc)
        # Only the first page should survive
        assert len(result.pages) == 1
        assert "Real content" in result.pages[0].text

    def test_empty_pages_list(self) -> None:
        doc = LoadedDocument(file_path=Path("x.pdf"), file_type="pdf", pages=[])
        result = clean_document(doc)
        assert result.pages == []

    def test_preserves_factual_content_across_pages(self) -> None:
        doc = _doc(
            "Benefit: ₹6,000 per year.",
            "Not eligible: income above ₹2,00,000.",
            "Deadline: 31 March 2026.",
        )
        result = clean_document(doc)
        assert "₹6,000 per year" in result.pages[0].text
        assert "Not eligible" in result.pages[1].text
        assert "31 March 2026" in result.pages[2].text

    def test_full_text_property_works_after_cleaning(self) -> None:
        doc = _doc("  Alpha.  ", "  Beta.  ")
        result = clean_document(doc)
        ft = result.full_text
        assert "Alpha." in ft
        assert "Beta." in ft
        # Pages are joined by double newline
        assert "\n\n" in ft


# ═══════════════════════════════════════════════════════════════════════════════
# 6. Package-level import (integration)
# ═══════════════════════════════════════════════════════════════════════════════

class TestPackageExports:
    def test_clean_text_importable_from_package(self) -> None:
        from verity.ingestion import clean_text as ct
        assert callable(ct)

    def test_clean_document_importable_from_package(self) -> None:
        from verity.ingestion import clean_document as cd
        assert callable(cd)

    def test_normalize_unicode_importable_from_package(self) -> None:
        from verity.ingestion import normalize_unicode as nu
        assert callable(nu)

    def test_remove_control_characters_importable_from_package(self) -> None:
        from verity.ingestion import remove_control_characters as rcc
        assert callable(rcc)

    def test_normalize_whitespace_importable_from_package(self) -> None:
        from verity.ingestion import normalize_whitespace as nw
        assert callable(nw)

    def test_b1_exports_still_present(self) -> None:
        """B1 exports must not have been removed."""
        from verity.ingestion import (  # noqa: F401
            LoadedDocument,
            PageContent,
            load_document,
            load_html,
            load_pdf,
        )
