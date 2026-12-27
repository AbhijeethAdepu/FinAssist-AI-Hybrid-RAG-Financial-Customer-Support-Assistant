
import json
import sys
import uuid
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.ingestion.embedder import load_embedding_model

INPUT_PATH = BACKEND_DIR / "data" / "processed" / "chunks.jsonl"
OUTPUT_DIR = BACKEND_DIR / "data" / "embedding_ready"
OUTPUT_PATH = OUTPUT_DIR / "chunks.jsonl"

MAX_TOKENS = 480


def count_tokens(tokenizer, text):
    return len(
        tokenizer(
            text,
            add_special_tokens=True,
            truncation=False,
        )["input_ids"]
    )


def split_oversized_table(chunk, tokenizer):
    """Split table by complete rows while preserving table context."""

    lines = chunk["text"].splitlines()

    try:
        separator_index = lines.index("")
    except ValueError:
        raise ValueError("Table chunk has no context/row separator.")

    context = "\n".join(lines[:separator_index]).strip()
    rows = [
        line.strip()
        for line in lines[separator_index + 1:]
        if line.strip()
    ]

    metadata = chunk["metadata"]
    headers = metadata.get("headers", [])

    header_context = " | ".join(headers)

    prefix = (
        f"{context}\n"
        f"Columns: {header_context}\n"
    )

    groups = []
    current_rows = []

    for row in rows:
        candidate_rows = current_rows + [row]
        candidate_text = prefix + "\n".join(candidate_rows)

        if count_tokens(tokenizer, candidate_text) <= MAX_TOKENS:
            current_rows.append(row)
            continue

        if not current_rows:
            raise ValueError(
                f"A single table row exceeds {MAX_TOKENS} tokens: {row}"
            )

        groups.append(current_rows)
        current_rows = [row]

        if count_tokens(tokenizer, prefix + row) > MAX_TOKENS:
            raise ValueError(
                f"A single table row exceeds {MAX_TOKENS} tokens: {row}"
            )

    if current_rows:
        groups.append(current_rows)

    split_chunks = []

    for index, group in enumerate(groups, start=1):
        new_chunk = {
            "text": prefix + "\n".join(group),
            "metadata": {
                **metadata,
                "row_count": len(group),
                "parent_chunk_id": chunk["chunk_id"],
                "part_index": index,
                "part_count": len(groups),
            },
            "chunk_id": str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"{chunk['chunk_id']}:part:{index}",
                )
            ),
        }

        split_chunks.append(new_chunk)

    return split_chunks


def main():
    model = load_embedding_model()
    tokenizer = model.tokenizer

    chunks = [
        json.loads(line)
        for line in INPUT_PATH.open(encoding="utf-8")
    ]

    prepared_chunks = []
    split_count = 0

    for chunk in chunks:
        token_count = count_tokens(tokenizer, chunk["text"])

        if token_count <= MAX_TOKENS:
            prepared_chunks.append(chunk)
            continue

        if chunk["metadata"]["content_type"] != "table":
            raise ValueError(
                f"Oversized non-table chunk: {chunk['chunk_id']} "
                f"({token_count} tokens)"
            )

        parts = split_oversized_table(chunk, tokenizer)
        prepared_chunks.extend(parts)
        split_count += 1

        print(
            f"Split {chunk['metadata']['source']} "
            f"table {chunk['metadata']['table_index']} "
            f"into {len(parts)} chunks."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        for chunk in prepared_chunks:
            file.write(
                json.dumps(chunk, ensure_ascii=False) + "\n"
            )

    # Final token-limit validation.
    oversized = [
        chunk for chunk in prepared_chunks
        if count_tokens(tokenizer, chunk["text"]) > MAX_TOKENS
    ]

    print("\nEMBEDDING DATASET PREPARATION")
    print("=" * 45)
    print(f"Original chunks:       {len(chunks)}")
    print(f"Oversized tables split: {split_count}")
    print(f"Prepared chunks:       {len(prepared_chunks)}")
    print(f"Remaining oversized:   {len(oversized)}")
    print(f"Output: {OUTPUT_PATH}")

    if oversized:
        raise RuntimeError("Some chunks still exceed the token limit.")

    print("\nEmbedding-ready dataset validated!")


if __name__ == "__main__":
    main()
