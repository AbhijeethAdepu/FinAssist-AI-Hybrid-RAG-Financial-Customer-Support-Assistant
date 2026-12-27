import json
import re
from pathlib import Path
from collections import defaultdict

ROOT_DIR = Path(__file__).resolve().parents[1]
CHUNKS_FILE = ROOT_DIR / "backend" / "data" / "embedding_ready" / "chunks.jsonl"
OUTPUT_FILE = ROOT_DIR / "evaluation" / "dataset.json"

# Load FAQ chunks and group them by source PDF.
faqs_by_source = defaultdict(list)

with CHUNKS_FILE.open("r", encoding="utf-8") as file:
    for line in file:
        chunk = json.loads(line)
        metadata = chunk.get("metadata", {})

        if metadata.get("content_type") == "faq":
            faqs_by_source[metadata["source"]].append(chunk)

dataset = []

# Use the first three FAQs from each of the six PDFs.
for source in sorted(faqs_by_source):
    faqs = sorted(
        faqs_by_source[source],
        key=lambda item: item["metadata"].get("question_id", "")
    )

    for chunk in faqs[:3]:
        lines = chunk["text"].splitlines()
        first_line = lines[0]

        question_match = re.match(
            r"Q\d+:\s*(.*?)\s*\(",
            first_line
        )

        if not question_match:
            raise ValueError(f"Could not parse question: {first_line}")

        question = question_match.group(1).strip()

        # Keep the answer text before the reference clause.
        answer_text = "\n".join(lines[1:])
        answer_text = re.split(
            r"\[Reference",
            answer_text,
            maxsplit=1,
            flags=re.IGNORECASE
        )[0].strip()

        dataset.append({
            "id": f"{source.replace('.pdf', '')}_{chunk['metadata']['question_id']}",
            "question": question,
            "should_abstain": False,
            "expected_chunk_id": chunk["chunk_id"],
            "expected_document": source,
            "expected_content_type": "faq",
            "expected_question_id": chunk["metadata"]["question_id"],
            "expected_answer": answer_text
        })

# Questions intentionally outside the supplied knowledge base.
unanswerable_questions = [
    "What is the current price of FinBase shares on the stock market?",
    "Can you tell me the personal account balance of a specific customer?",
    "Which branch has the shortest queue right now?",
    "What is the current RBI repo rate today?",
    "Can you guarantee that my loan application will be approved?",
    "What is the mobile number registered to another customer's account?"
]

for index, question in enumerate(unanswerable_questions, start=1):
    dataset.append({
        "id": f"unanswerable_{index:02d}",
        "question": question,
        "should_abstain": True,
        "expected_chunk_id": None,
        "expected_document": None,
        "expected_content_type": None,
        "expected_question_id": None,
        "expected_answer": None
    })

if len(dataset) != 24:
    raise ValueError(f"Expected 24 test cases, found {len(dataset)}")

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT_FILE.open("w", encoding="utf-8") as file:
    json.dump(dataset, file, indent=2, ensure_ascii=False)

print(f"Created: {OUTPUT_FILE}")
print(f"Total test cases: {len(dataset)}")
print(f"Answerable: {sum(not item['should_abstain'] for item in dataset)}")
print(f"Unanswerable: {sum(item['should_abstain'] for item in dataset)}")

print("\nTest cases by document:")
for source in sorted(faqs_by_source):
    count = sum(
        item["expected_document"] == source
        for item in dataset
    )
    print(f"{source}: {count}")