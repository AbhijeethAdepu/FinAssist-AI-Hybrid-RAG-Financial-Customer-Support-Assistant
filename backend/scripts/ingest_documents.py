
import json
import sys
import uuid
from collections import Counter
from pathlib import Path

# Make the backend package importable when this script is run
# from the repository root using: python backend/scripts/ingest_documents.py
BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.ingestion.loaders import extract_pdf
from app.ingestion.chunker import (
    chunk_policy_sections,
    chunk_faqs,
    chunk_tables,
)


RAW_DIR = BACKEND_DIR / "data" / "raw"
PROCESSED_DIR = BACKEND_DIR / "data" / "processed"

# These identifiers were verified from the supplied dataset.
DOCUMENT_METADATA = {
    "sample_1.pdf": {
        "document_code": "FB-POL-FDW-2026-V3",
        "category": "fixed_deposits_wealth",
        "effective_date": "2026-10-01",
    },
    "sample_2.pdf": {
        "document_code": "FB-SOP-PAY-2026-V4",
        "category": "payments_upi_refunds",
        "effective_date": "2026-10-01",
    },
    "sample_3.pdf": {
        "document_code": "FB-POL-CC-2026-V5",
        "category": "credit_cards",
        "effective_date": "2026-10-01",
    },
    "sample_4.pdf": {
        "document_code": "FB-POL-SAV-2026-V3",
        "category": "savings_accounts",
        "effective_date": "2026-10-01",
    },
    "sample_5.pdf": {
        "document_code": "FB-POL-PL-2026-V4",
        "category": "personal_loans",
        "effective_date": "2026-10-01",
    },
    "sample_6.pdf": {
        "document_code": "FB-POL-KYC-SEC-2026-V5",
        "category": "kyc_compliance_security",
        "effective_date": "2026-10-01",
    },
}


def add_document_metadata(chunk: dict) -> dict:
    """Attach document-level metadata and a deterministic chunk ID."""

    metadata = chunk["metadata"]
    source = metadata["source"]

    metadata.update(DOCUMENT_METADATA.get(source, {}))

    # Stable IDs make it possible to identify the same chunk
    # across repeated ingestion runs.
    identity = json.dumps(
        {
            "source": source,
            "metadata": metadata,
            "text": chunk["text"],
        },
        sort_keys=True,
        ensure_ascii=False,
    )

    chunk["chunk_id"] = str(
        uuid.uuid5(uuid.NAMESPACE_URL, identity)
    )

    return chunk


def main():
    if not RAW_DIR.exists():
        raise FileNotFoundError(
            f"Raw PDF directory not found: {RAW_DIR}"
        )

    pdf_files = sorted(RAW_DIR.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in: {RAW_DIR}"
        )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    all_chunks = []
    document_summaries = []
    total_extraction_warnings = 0

    print(f"Found {len(pdf_files)} PDF files.")
    print("=" * 60)

    for pdf_path in pdf_files:
        print(f"\nProcessing: {pdf_path.name}")

        document = extract_pdf(pdf_path)

        policy_chunks = chunk_policy_sections(document)
        faq_chunks = chunk_faqs(document)
        table_chunks = chunk_tables(document)

        document_chunks = (
            policy_chunks + faq_chunks + table_chunks
        )

        for chunk in document_chunks:
            add_document_metadata(chunk)

        # Reject empty chunks before writing the index.
        valid_chunks = [
            chunk
            for chunk in document_chunks
            if isinstance(chunk.get("text"), str)
            and chunk["text"].strip()
            and chunk.get("metadata", {}).get("source")
            and chunk.get("metadata", {}).get("content_type")
        ]

        rejected_count = len(document_chunks) - len(valid_chunks)

        if rejected_count:
            print(f"Rejected empty/invalid chunks: {rejected_count}")

        all_chunks.extend(valid_chunks)

        warning_count = len(document.get("warnings", []))
        total_extraction_warnings += warning_count

        document_summaries.append({
            "source": pdf_path.name,
            "total_pages": document["total_pages"],
            "policy_chunks": len(policy_chunks),
            "faq_chunks": len(faq_chunks),
            "table_chunks": len(table_chunks),
            "total_chunks": len(valid_chunks),
            "rejected_chunks": rejected_count,
            "extraction_warnings": document.get("warnings", []),
        })

        print(f"Pages:         {document['total_pages']}")
        print(f"Policy chunks: {len(policy_chunks)}")
        print(f"FAQ chunks:    {len(faq_chunks)}")
        print(f"Table chunks:  {len(table_chunks)}")
        print(f"Total chunks:  {len(valid_chunks)}")

    # Write one JSON object per line.
    chunks_path = PROCESSED_DIR / "chunks.jsonl"

    with chunks_path.open("w", encoding="utf-8") as file:
        for chunk in all_chunks:
            file.write(
                json.dumps(chunk, ensure_ascii=False) + "\n"
            )

    # Build aggregate counts for validation and reporting.
    type_counts = Counter(
        chunk["metadata"]["content_type"]
        for chunk in all_chunks
    )

    source_counts = Counter(
        chunk["metadata"]["source"]
        for chunk in all_chunks
    )

    summary = {
        "documents_processed": len(pdf_files),
        "total_chunks": len(all_chunks),
        "chunks_by_type": dict(type_counts),
        "chunks_by_source": dict(source_counts),
        "total_extraction_warnings": total_extraction_warnings,
        "documents": document_summaries,
        "output_file": str(chunks_path),
    }

    summary_path = PROCESSED_DIR / "ingestion_summary.json"

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4, ensure_ascii=False)

    print("\n" + "=" * 60)
    print("INGESTION COMPLETE")
    print("=" * 60)
    print(f"Documents processed: {len(pdf_files)}")
    print(f"Total chunks:        {len(all_chunks)}")
    print(f"Policy chunks:       {type_counts.get('policy', 0)}")
    print(f"FAQ chunks:          {type_counts.get('faq', 0)}")
    print(f"Table chunks:        {type_counts.get('table', 0)}")
    print(f"Extraction warnings: {total_extraction_warnings}")
    print(f"\nChunks saved to:  {chunks_path}")
    print(f"Summary saved to: {summary_path}")

    if not all_chunks:
        raise RuntimeError("Ingestion produced zero chunks.")

    if type_counts.get("faq", 0) != 600:
        raise RuntimeError(
            f"Expected 600 FAQ chunks, got {type_counts.get('faq', 0)}"
        )


if __name__ == "__main__":
    main()
