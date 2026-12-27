
import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.ingestion.embedder import load_embedding_model

CHUNKS_PATH = BACKEND_DIR / "data" / "processed" / "chunks.jsonl"

model = load_embedding_model()
tokenizer = model.tokenizer
max_tokens = model.max_seq_length

chunks = [
    json.loads(line)
    for line in CHUNKS_PATH.open(encoding="utf-8")
]

oversized = []
type_counts = {}

for chunk in chunks:
    token_count = len(
        tokenizer(
            chunk["text"],
            add_special_tokens=True,
            truncation=False,
        )["input_ids"]
    )

    content_type = chunk["metadata"]["content_type"]

    type_counts.setdefault(content_type, {
        "total": 0,
        "oversized": 0,
        "maximum_tokens": 0,
    })

    stats = type_counts[content_type]
    stats["total"] += 1
    stats["maximum_tokens"] = max(
        stats["maximum_tokens"], token_count
    )

    if token_count > max_tokens:
        stats["oversized"] += 1
        oversized.append({
            "chunk_id": chunk["chunk_id"],
            "source": chunk["metadata"]["source"],
            "content_type": content_type,
            "tokens": token_count,
            "section": chunk["metadata"].get("section_title"),
            "question_id": chunk["metadata"].get("question_id"),
        })

print(f"Model maximum sequence length: {max_tokens}")
print(f"Total chunks inspected: {len(chunks)}")

print("\nStatistics by content type:")

for content_type, stats in type_counts.items():
    print(
        f"{content_type}: "
        f"{stats['total']} total, "
        f"{stats['oversized']} oversized, "
        f"maximum {stats['maximum_tokens']} tokens"
    )

print(f"\nTotal oversized chunks: {len(oversized)}")

for item in oversized[:20]:
    print(item)
