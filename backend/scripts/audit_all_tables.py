from pathlib import Path
from collections import defaultdict
import re
import pymupdf

BACKEND_DIR = Path(__file__).resolve().parents[1]
PDF_DIR = BACKEND_DIR / "data" / "raw"


def normalize_currency(text):
    return re.sub(r"\bI(?=\d)", "₹", text)


def audit_pdf(pdf_path):
    doc = pymupdf.open(pdf_path)
    tables_found = defaultdict(list)
    extraction_errors = []

    for page_number, page in enumerate(doc, start=1):
        try:
            result = page.find_tables()

            for table in result.tables:
                rows = table.extract()

                if not rows:
                    continue

                cleaned_rows = [
                    tuple(
                        normalize_currency(cell.strip())
                        if cell else ""
                        for cell in row
                    )
                    for row in rows
                ]

                signature = tuple(cleaned_rows)

                tables_found[signature].append({
                    "page": page_number,
                    "rows": len(rows),
                    "columns": table.col_count,
                })

        except Exception as error:
            extraction_errors.append((page_number, str(error)))

    print(f"\n{'=' * 60}")
    print(f"PDF: {pdf_path.name}")
    print(f"Pages: {len(doc)}")
    print(f"Total table detections: {sum(map(len, tables_found.values()))}")
    print(f"Unique table contents: {len(tables_found)}")

    for index, (signature, occurrences) in enumerate(
        tables_found.items(), start=1
    ):
        first = occurrences[0]

        print(f"\nTable group {index}")
        print(f"Dimensions: {first['rows']} x {first['columns']}")
        print(f"Occurrences: {len(occurrences)}")
        print(f"Pages: {[item['page'] for item in occurrences]}")
        print(f"Header: {signature[0]}")

        for row in signature[1:3]:
            print("Sample row:", row)

    if extraction_errors:
        print("\nExtraction errors:", extraction_errors)

    doc.close()

def inspect_pages(filename, page_numbers):
    pdf_path = PDF_DIR / filename
    doc = pymupdf.open(pdf_path)

    for page_number in page_numbers:
        print(f"\n{'=' * 50}")
        print(f"{filename} | PAGE {page_number}")
        print(doc[page_number - 1].get_text("text"))

    doc.close()

inspect_pages("sample_2.pdf", [5, 6])
inspect_pages("sample_3.pdf", [3, 4, 6])
inspect_pages("sample_4.pdf", [3])


if __name__ == "__main__":
    pdf_files = sorted(PDF_DIR.glob("*.pdf"))

    if not pdf_files:
        print("No PDFs found!")
    else:
        for pdf_path in pdf_files:
            audit_pdf(pdf_path)