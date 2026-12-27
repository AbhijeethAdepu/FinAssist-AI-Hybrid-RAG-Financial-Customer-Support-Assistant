import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.ingestion.loaders import extract_pdf
from app.ingestion.chunker import chunk_tables

RAW_DIR = BACKEND_DIR / "data" / "raw"

for pdf_path in sorted(RAW_DIR.glob("*.pdf")):
    document = extract_pdf(pdf_path)
    chunks = chunk_tables(document)

    unknown_chunks = [
        chunk for chunk in chunks
        if chunk["metadata"]["table_type"] == "unknown"
    ]

    print(f"\n{'=' * 60}")
    print(f"Document: {pdf_path.name}")
    print(f"Unknown tables: {len(unknown_chunks)}")
    print("=" * 60)

    for chunk in unknown_chunks:
        print("\nMetadata:")
        print(chunk["metadata"])
        print("\nExtracted text:")
        print(chunk["text"])