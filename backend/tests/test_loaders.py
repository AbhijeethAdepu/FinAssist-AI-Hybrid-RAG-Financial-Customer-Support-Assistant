
from app.ingestion import loaders


class FakeTable:
    def __init__(self, rows):
        self.rows = rows

    def extract(self):
        return self.rows


class FakeTables:
    def __init__(self, tables):
        self.tables = tables


class FakePage:
    def __init__(self, text, tables=None, extraction_error=None):
        self.text = text
        self.tables = tables or []
        self.extraction_error = extraction_error

    def get_text(self, mode):
        assert mode == "text"
        return self.text

    def find_tables(self):
        if self.extraction_error:
            raise self.extraction_error
        return FakeTables(self.tables)


class FakeDocument:
    def __init__(self, pages):
        self.pages = pages

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        pass

    def __iter__(self):
        return iter(self.pages)


def test_extract_pdf_rejects_missing_file(tmp_path):
    missing_file = tmp_path / "missing.pdf"

    try:
        loaders.extract_pdf(missing_file)
        assert False, "Expected FileNotFoundError"
    except FileNotFoundError:
        pass


def test_extract_pdf_returns_page_text_and_metadata(tmp_path, monkeypatch):
    pdf_file = tmp_path / "sample.pdf"
    pdf_file.touch()

    fake_document = FakeDocument([
        FakePage("Fixed deposit interest rates"),
        FakePage("Premature withdrawal rules"),
    ])

    monkeypatch.setattr(
        loaders.pymupdf,
        "open",
        lambda path: fake_document,
    )

    result = loaders.extract_pdf(pdf_file)

    assert result["source"] == "sample.pdf"
    assert result["file_path"] == str(pdf_file)
    assert result["total_pages"] == 2
    assert len(result["pages"]) == 2
    assert result["pages"][0]["page_number"] == 1
    assert result["pages"][0]["text"] == "Fixed deposit interest rates"
    assert result["warnings"] == []


def test_extract_pdf_extracts_tables_and_preserves_page_number(
    tmp_path, monkeypatch
):
    pdf_file = tmp_path / "sample.pdf"
    pdf_file.touch()

    fake_table = FakeTable([
        ["Tenure", "Interest Rate"],
        ["1 year", "7.0%"],
    ])

    fake_document = FakeDocument([
        FakePage("FD interest table", tables=[fake_table]),
    ])

    monkeypatch.setattr(
        loaders.pymupdf,
        "open",
        lambda path: fake_document,
    )

    result = loaders.extract_pdf(pdf_file)

    extracted_table = result["pages"][0]["tables"][0]

    assert extracted_table["table_index"] == 1
    assert extracted_table["page_number"] == 1
    assert extracted_table["rows"][0] == ["Tenure", "Interest Rate"]
    assert result["warnings"] == []


def test_extract_pdf_warns_about_small_table_fragments(
    tmp_path, monkeypatch
):
    pdf_file = tmp_path / "sample.pdf"
    pdf_file.touch()

    fake_table = FakeTable([
        ["Transaction Limit", "₹50,000"],
    ])

    fake_document = FakeDocument([
        FakePage("Transaction limits", tables=[fake_table]),
    ])

    monkeypatch.setattr(
        loaders.pymupdf,
        "open",
        lambda path: fake_document,
    )

    result = loaders.extract_pdf(pdf_file)

    assert len(result["pages"][0]["tables"]) == 1
    assert len(result["warnings"]) == 1
    assert "Page 1" in result["warnings"][0]
    assert "fewer than 2 rows" in result["warnings"][0]


def test_extract_pdf_skips_empty_tables(tmp_path, monkeypatch):
    pdf_file = tmp_path / "sample.pdf"
    pdf_file.touch()

    fake_document = FakeDocument([
        FakePage("Some page text", tables=[FakeTable([])]),
    ])

    monkeypatch.setattr(
        loaders.pymupdf,
        "open",
        lambda path: fake_document,
    )

    result = loaders.extract_pdf(pdf_file)

    assert result["pages"][0]["tables"] == []
    assert result["warnings"] == []


def test_extract_pdf_records_table_extraction_failure(
    tmp_path, monkeypatch
):
    pdf_file = tmp_path / "sample.pdf"
    pdf_file.touch()

    fake_document = FakeDocument([
        FakePage(
            "Page text is still available",
            extraction_error=RuntimeError("Table parsing failed"),
        ),
    ])

    monkeypatch.setattr(
        loaders.pymupdf,
        "open",
        lambda path: fake_document,
    )

    result = loaders.extract_pdf(pdf_file)

    assert result["pages"][0]["text"] == "Page text is still available"
    assert result["pages"][0]["tables"] == []
    assert len(result["warnings"]) == 1
    assert "Table extraction failed" in result["warnings"][0]
