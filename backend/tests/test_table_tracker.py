
from app.ingestion.table_tracker import track_document_tables
from app.ingestion.table_schemas import recognize_table


def test_recognize_table_by_header():
    rows = [
        [
            "Protocol ID",
            "Response Code",
            "System Meaning",
            "Customer Message",
            "Action",
        ],
        [
            "PAY-ERR-001",
            "U30",
            "Transaction failed",
            "Please retry",
            "Retry transaction",
        ],
    ]

    result = recognize_table(rows)

    assert result["table_type"] == "payment_error_codes"
    assert result["is_continuation"] is False


def test_recognize_table_by_known_identifier():
    rows = [
        [
            "PAY-ERR-001",
            "U30",
            "Transaction failed",
            "Please retry",
            "Retry transaction",
        ],
    ]

    result = recognize_table(rows)

    assert result["table_type"] == "payment_error_codes"
    assert result["is_continuation"] is True


def test_track_valid_cross_page_continuation():
    headers = [
        "Security Layer",
        "Standard Implemented",
        "Frequency",
        "Audit Body",
        "Certification",
    ]

    document = {
        "source": "sample_test.pdf",
        "pages": [
            {
                "page_number": 1,
                "tables": [
                    {
                        "table_index": 1,
                        "rows": [
                            headers,
                            [
                                "Data at Rest",
                                "AES-256",
                                "Continuous",
                                "Internal Audit",
                                "ISO 27001",
                            ],
                        ],
                    }
                ],
            },
            {
                "page_number": 2,
                "tables": [
                    {
                        "table_index": 1,
                        "rows": [
                            [
                                "Data in Transit",
                                "TLS 1.3",
                                "Continuous",
                                "Internal Audit",
                                "ISO 27001",
                            ],
                            [
                                "Mobile App VAPT",
                                "Regular Testing",
                                "Annual",
                                "External Audit",
                                "CERT-In",
                            ],
                        ],
                    }
                ],
            },
        ],
    }

    results = track_document_tables(document)

    assert len(results) == 2

    assert results[0]["table_type"] == "security_standards"
    assert results[0]["is_continuation"] is False

    assert results[1]["table_type"] == "security_standards"
    assert results[1]["is_continuation"] is True

    assert results[1]["page_number"] == 2


def test_unknown_table_is_not_misclassified():
    document = {
        "source": "sample_test.pdf",
        "pages": [
            {
                "page_number": 1,
                "tables": [
                    {
                        "table_index": 1,
                        "rows": [
                            ["Random A", "Random B"],
                            ["Value 1", "Value 2"],
                        ],
                    }
                ],
            }
        ],
    }

    results = track_document_tables(document)

    assert len(results) == 1
    assert results[0]["table_type"] == "unknown"
    assert results[0]["is_continuation"] is False


def test_continuation_requires_immediately_previous_page():
    headers = [
        "Security Layer",
        "Standard Implemented",
        "Frequency",
        "Audit Body",
        "Certification",
    ]

    document = {
        "source": "sample_test.pdf",
        "pages": [
            {
                "page_number": 1,
                "tables": [
                    {
                        "table_index": 1,
                        "rows": [
                            headers,
                            [
                                "Data at Rest",
                                "AES-256",
                                "Continuous",
                                "Internal Audit",
                                "ISO 27001",
                            ],
                        ],
                    }
                ],
            },
            {
                "page_number": 3,
                "tables": [
                    {
                        "table_index": 1,
                        "rows": [
                            [
                                "Data in Transit",
                                "TLS 1.3",
                                "Continuous",
                                "Internal Audit",
                                "ISO 27001",
                            ]
                        ],
                    }
                ],
            },
        ],
    }

    results = track_document_tables(document)

    assert results[1]["table_type"] == "unknown"
    assert results[1]["is_continuation"] is False
