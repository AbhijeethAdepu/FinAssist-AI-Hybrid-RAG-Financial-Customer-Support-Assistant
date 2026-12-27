
from app.ingestion.chunker import (
    chunk_faqs,
    chunk_policy_sections,
)


def test_policy_chunker_extracts_sections():
    document = {
        "source": "sample_test.pdf",
        "pages": [
            {
                "page_number": 1,
                "text": (
                    "Section 1: Fixed Deposit Rules\n"
                    "Minimum deposit is Rs. 1,000.\n"
                    "Tenure starts from booking date."
                ),
            },
            {
                "page_number": 2,
                "text": (
                    "Additional rules apply.\n"
                    "Section 2: Interest Rates\n"
                    "Interest is calculated annually."
                ),
            },
        ],
    }

    chunks = chunk_policy_sections(document)

    assert len(chunks) == 2

    assert chunks[0]["metadata"]["section_number"] == 1
    assert chunks[0]["metadata"]["section_title"] == "Fixed Deposit Rules"
    assert chunks[0]["metadata"]["page_start"] == 1
    assert chunks[0]["metadata"]["page_end"] == 2

    assert chunks[1]["metadata"]["section_number"] == 2
    assert chunks[1]["metadata"]["content_type"] == "policy"


def test_policy_chunker_skips_faq_directory():
    document = {
        "source": "sample_test.pdf",
        "pages": [
            {
                "page_number": 1,
                "text": (
                    "Section 1: Account Rules\n"
                    "Account rules apply.\n"
                    "Section 20: FAQ Directory\n"
                    "Q001: What is the minimum balance?"
                ),
            }
        ],
    }

    chunks = chunk_policy_sections(document)

    assert len(chunks) == 1
    assert chunks[0]["metadata"]["section_number"] == 1
    assert all(
        "FAQ Directory" not in chunk["text"]
        for chunk in chunks
    )


def test_faq_chunker_extracts_multiple_faqs():
    document = {
        "source": "sample_test.pdf",
        "pages": [
            {
                "page_number": 1,
                "text": (
                    "Q001: What is the minimum balance?\n"
                    "The minimum balance is Rs. 1,000.\n"
                    "Q002: What is the interest rate?\n"
                    "The interest rate is 7.5%."
                ),
            }
        ],
    }

    chunks = chunk_faqs(document)

    assert len(chunks) == 2

    assert chunks[0]["metadata"]["question_id"] == "Q001"
    assert chunks[1]["metadata"]["question_id"] == "Q002"

    assert chunks[0]["metadata"]["content_type"] == "faq"
    assert "minimum balance" in chunks[0]["text"].lower()


def test_faq_chunker_handles_faq_across_pages():
    document = {
        "source": "sample_test.pdf",
        "pages": [
            {
                "page_number": 1,
                "text": (
                    "Q001: What happens after early withdrawal?\n"
                    "A penalty applies based on the actual period."
                ),
            },
            {
                "page_number": 2,
                "text": (
                    "The applicable rate is reduced by 1%.\n"
                    "Q002: What is the minimum tenure?\n"
                    "The minimum tenure is 7 days."
                ),
            },
        ],
    }

    chunks = chunk_faqs(document)

    assert len(chunks) == 2

    first_faq = chunks[0]

    assert first_faq["metadata"]["page_start"] == 1
    assert first_faq["metadata"]["page_end"] == 2
    assert "reduced by 1%" in first_faq["text"]


def test_faq_chunker_stops_at_annexure():
    document = {
        "source": "sample_test.pdf",
        "pages": [
            {
                "page_number": 1,
                "text": (
                    "Q001: What is the account fee?\n"
                    "The account fee is zero.\n"
                    "Section A-EXT-01: Annexure\n"
                    "Q002: This should not be extracted."
                ),
            }
        ],
    }

    chunks = chunk_faqs(document)

    assert len(chunks) == 1
    assert chunks[0]["metadata"]["question_id"] == "Q001"
