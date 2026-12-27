
from pathlib import Path

import pymupdf


def extract_pdf(pdf_path: Path) -> dict:
    """
    Extract page text and tables from a PDF.

    Returns structured data while preserving page-level provenance.
    """

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    pages = []
    warnings = []

    with pymupdf.open(pdf_path) as document:

        for page_index, page in enumerate(document):

            page_number = page_index + 1

            # Extract regular page text
            page_text = page.get_text("text")

            # Extract tables separately
            extracted_tables = []

            try:
                tables = page.find_tables()

                for table_index, table in enumerate(tables.tables):

                    rows = table.extract()

                    if not rows:
                        continue

                    extracted_tables.append({
                        "table_index": table_index + 1,
                        "page_number": page_number,
                        "rows": rows,
                    })

                    # Flag suspiciously small table fragments.
                    if len(rows) < 2:
                        warnings.append(
                            f"Page {page_number}: "
                            f"Table {table_index + 1} has fewer than 2 rows."
                        )

            except Exception as exc:
                warnings.append(
                    f"Page {page_number}: Table extraction failed: {exc}"
                )

            pages.append({
                "page_number": page_number,
                "text": page_text,
                "tables": extracted_tables,
            })

    return {
        "source": pdf_path.name,
        "file_path": str(pdf_path),
        "total_pages": len(pages),
        "pages": pages,
        "warnings": warnings,
    }
