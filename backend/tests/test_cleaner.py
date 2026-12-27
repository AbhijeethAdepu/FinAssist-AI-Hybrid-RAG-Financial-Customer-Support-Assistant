
from app.ingestion.cleaner import (
    clean_text,
    normalize_currency,
    normalize_whitespace,
)


def test_normalize_currency_replaces_extracted_placeholder():
    text = "Minimum balance: I1,000"

    result = normalize_currency(text)

    assert result == "Minimum balance: \u20b91,000"


def test_normalize_currency_does_not_replace_normal_letter_i():
    text = "Interest is calculated daily."

    result = normalize_currency(text)

    assert result == text


def test_normalize_currency_handles_multiple_values():
    text = "Fee: I500\nLimit: I1,00,000"

    result = normalize_currency(text)

    assert result == "Fee: \u20b9500\nLimit: \u20b91,00,000"


def test_normalize_whitespace_removes_extra_spaces():
    text = "  FinBase    Policy   "

    result = normalize_whitespace(text)

    assert result == "FinBase Policy"


def test_normalize_whitespace_keeps_one_blank_line():
    text = "First line\n\n\n\nSecond line"

    result = normalize_whitespace(text)

    assert result == "First line\n\nSecond line"


def test_clean_text_applies_all_cleaning_operations():
    text = "  Minimum balance: I1,000   \n\n\n Interest rate: 7.5%  "

    result = clean_text(text)

    assert result == (
        "Minimum balance: \u20b91,000\n\n"
        "Interest rate: 7.5%"
    )
