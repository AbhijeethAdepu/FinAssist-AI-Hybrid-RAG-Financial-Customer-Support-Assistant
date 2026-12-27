import json
import re
import sys
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from statistics import mean

import numpy as np


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT_DIR / "backend"
sys.path.insert(0, str(BACKEND_DIR))

DATASET_PATH = ROOT_DIR / "evaluation" / "dataset.json"
ANSWER_RESULTS_PATH = (
    ROOT_DIR / "evaluation" / "results" / "answer_evaluation_results.json"
)
OUTPUT_PATH = (
    ROOT_DIR / "evaluation" / "results" / "correctness_results.json"
)


# --------------------------------------------------
# NUMERIC FACT EXTRACTION
# --------------------------------------------------

# Only extract numbers that carry financial or time-related meaning.
# Standalone values such as FAQ numbering ("1)") and section numbers
# are deliberately excluded.
NUMBER_PATTERN = re.compile(
    r"₹\s*\d[\d,]*(?:\.\d+)?"                                  # Currency
    r"|\b\d[\d,]*(?:\.\d+)?\s*%"                              # Percentages
    r"|\bT\s*\+\s*\d+\s*(?:business\s+days?|calendar\s+days?|days?)"  # T+N
    r"|\b\d[\d,]*(?:\.\d+)?"
    r"(?:\s*(?:to|[-–])\s*\d[\d,]*(?:\.\d+)?)?"
    r"\s*-?\s*(?:p\.a\.|pa\b|business\s+days?|calendar\s+days?|"
    r"days?|hours?|months?|years?)",                          # Durations/ranges
    re.IGNORECASE,
)


def _normalize_decimal(number_text: str) -> str:
    """Remove thousands separators and normalize decimal representation."""
    number_text = number_text.replace(",", "")
    try:
        number = Decimal(number_text)
        return format(number.normalize(), "f")
    except InvalidOperation:
        return number_text


def normalize_number(raw: str) -> str:
    """Normalize currency, percentage, settlement periods and durations."""
    raw = re.sub(r"\s+", " ", raw.strip().lower())

    # Normalize settlement periods such as T+2 business days.
    settlement = re.fullmatch(
        r"t\s*\+\s*(\d+)\s*(business\s+days?|calendar\s+days?|days?)",
        raw,
        re.IGNORECASE,
    )
    if settlement:
        unit = settlement.group(2).lower()
        return f"t+{settlement.group(1)} {unit}"

    has_rupee = raw.startswith("₹")
    has_percent = "%" in raw

    number_texts = re.findall(r"\d[\d,]*(?:\.\d+)?", raw)
    normalized_numbers = [
        _normalize_decimal(number_text) for number_text in number_texts
    ]

    unit_match = re.search(
        r"(p\.a\.|pa|business\s+days?|calendar\s+days?|"
        r"days?|hours?|months?|years?)",
        raw,
        re.IGNORECASE,
    )
    unit = unit_match.group(1).lower() if unit_match else ""

    # Canonicalize common duration units.
    unit_aliases = {
        "day": "day",
        "days": "day",
        "hour": "hour",
        "hours": "hour",
        "month": "month",
        "months": "month",
        "year": "year",
        "years": "year",
        "pa": "p.a.",
        "p.a.": "p.a.",
    }
    unit = unit_aliases.get(unit, unit)

    prefix = "₹" if has_rupee else ""
    suffix = "%" if has_percent else ""

    if len(normalized_numbers) >= 2:
        number_part = f"{normalized_numbers[0]} to {normalized_numbers[1]}"
    elif normalized_numbers:
        number_part = normalized_numbers[0]
    else:
        return raw

    if unit:
        suffix = f"{suffix} {unit}".strip()

    if suffix.startswith("%"):
        return f"{prefix}{number_part}{suffix}".strip()

    if suffix:
        return f"{prefix}{number_part} {suffix}".strip()
    return f"{prefix}{number_part}".strip()


def extract_numeric_facts(text: str) -> set[str]:
    """
    Extract meaningful financial/time numeric facts.

    Excludes standalone FAQ numbering and section references, while
    retaining currency, percentages, T+N settlement periods, durations,
    and ranges such as "1 to 2-year".
    """
    text = re.sub(
        r"\bsection\s+\d+(?:\.\d+)?",
        "",
        text,
        flags=re.IGNORECASE,
    )

    return {
        normalize_number(match.group(0))
        for match in NUMBER_PATTERN.finditer(text)
        if re.search(r"\d", match.group(0))
    }


# --------------------------------------------------
# NUMERIC FACT EVALUATION
# --------------------------------------------------

def evaluate_numeric_facts(
    expected_answer: str,
    generated_answer: str,
) -> dict:
    expected_facts = extract_numeric_facts(expected_answer)
    generated_facts = extract_numeric_facts(generated_answer)

    matched = expected_facts & generated_facts
    missing = expected_facts - generated_facts
    additional = generated_facts - expected_facts

    coverage = (
        len(matched) / len(expected_facts)
        if expected_facts
        else None
    )

    return {
        "expected_numeric_facts": sorted(expected_facts),
        "generated_numeric_facts": sorted(generated_facts),
        "matched_numeric_facts": sorted(matched),
        "missing_numeric_facts": sorted(missing),
        "additional_numeric_facts": sorted(additional),
        "numeric_fact_coverage": (
            round(coverage, 4) if coverage is not None else None
        ),
    }


# --------------------------------------------------
# SEMANTIC SIMILARITY
# --------------------------------------------------

def calculate_semantic_similarities(
    pairs: list[tuple[str, str]],
) -> list[float]:
    """
    Calculate cosine similarity using the existing BGE-Small embedding
    model. No Gemini API calls are made.
    """
    if not pairs:
        return []

    from app.ingestion.embedder import load_embedding_model

    model = load_embedding_model()
    texts = []

    for expected, generated in pairs:
        texts.extend([expected, generated])

    embeddings = model.encode(
        texts,
        batch_size=16,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    similarities = []
    for index in range(0, len(embeddings), 2):
        expected_vector = embeddings[index]
        generated_vector = embeddings[index + 1]
        similarity = float(np.dot(expected_vector, generated_vector))
        similarities.append(round(similarity, 4))

    return similarities


# --------------------------------------------------
# SINGLE ANSWER EVALUATION
# --------------------------------------------------

def evaluate_answer(
    dataset_item: dict,
    answer_result: dict,
    semantic_similarity: float,
) -> dict:
    expected_answer = dataset_item["expected_answer"]
    generated_answer = answer_result.get("answer") or ""

    numeric_result = evaluate_numeric_facts(
        expected_answer,
        generated_answer,
    )

    sources = answer_result.get("sources", [])
    expected_chunk_id = dataset_item.get("expected_chunk_id")
    expected_document = dataset_item.get("expected_document")

    # Retrieval: was the expected chunk present among selected sources?
    retrieved_chunk_ids = {
        source.get("chunk_id")
        for source in sources
        if source.get("chunk_id")
    }
    expected_chunk_retrieved = (
        expected_chunk_id in retrieved_chunk_ids
        if expected_chunk_id
        else False
    )

    # Citation usage: did the answer cite the source ID associated
    # with the expected chunk? Grounding returns IDs such as ["S1", "S2"].
    grounding = answer_result.get("grounding", {})
    cited_source_ids = set(grounding.get("cited_source_ids", []))

    actually_cited_chunk_ids = {
        source.get("chunk_id")
        for source in sources
        if source.get("citation_id") in cited_source_ids
        and source.get("chunk_id")
    }
    expected_chunk_cited = (
        expected_chunk_id in actually_cited_chunk_ids
        if expected_chunk_id
        else False
    )

    expected_document_found = any(
        source.get("source") == expected_document
        for source in sources
    )

    return {
        "id": dataset_item["id"],
        "question": dataset_item["question"],
        "expected_answer": expected_answer,
        "generated_answer": generated_answer,
        "semantic_similarity": semantic_similarity,
        **numeric_result,
        "expected_chunk_id": expected_chunk_id,
        "expected_chunk_retrieved": expected_chunk_retrieved,
        "expected_chunk_cited": expected_chunk_cited,
        "expected_document_found": expected_document_found,
        "citation_valid": answer_result.get("citation_valid", False),
    }


# --------------------------------------------------
# METRICS
# --------------------------------------------------

def calculate_metrics(
    answer_results: list[dict],
    correctness_results: list[dict],
    total_questions: int,
) -> dict:
    answerable = correctness_results

    numeric_scores = [
        item["numeric_fact_coverage"]
        for item in answerable
        if item["numeric_fact_coverage"] is not None
    ]

    semantic_scores = [
        item["semantic_similarity"]
        for item in answerable
    ]

    abstention_checks = []
    unanswerable_count = 0

    for result in answer_results:
        if result.get("should_abstain"):
            unanswerable_count += 1
            grounding = result.get("grounding", {})
            actual_abstention = grounding.get(
                "is_abstention",
                result.get("actual_abstention", False),
            )
            abstention_checks.append(bool(actual_abstention))
        else:
            abstention_checks.append(
                result.get("abstention_correct", False)
            )

    return {
        "total_questions": total_questions,
        "answerable_questions": len(answerable),
        "unanswerable_questions": unanswerable_count,
        "mean_semantic_similarity": (
            round(mean(semantic_scores), 4) if semantic_scores else None
        ),
        "mean_numeric_fact_coverage": (
            round(mean(numeric_scores), 4) if numeric_scores else None
        ),
        "numeric_cases_evaluated": len(numeric_scores),
        "expected_chunk_retrieval_percent": (
            round(
                mean([
                    item["expected_chunk_retrieved"]
                    for item in answerable
                ]) * 100,
                2,
            )
            if answerable else None
        ),
        "expected_chunk_citation_percent": (
            round(
                mean([
                    item["expected_chunk_cited"]
                    for item in answerable
                ]) * 100,
                2,
            )
            if answerable else None
        ),
        "expected_document_coverage_percent": (
            round(
                mean([
                    item["expected_document_found"]
                    for item in answerable
                ]) * 100,
                2,
            )
            if answerable else None
        ),
        "citation_validity_percent": (
            round(
                mean([
                    item["citation_valid"]
                    for item in answerable
                ]) * 100,
                2,
            )
            if answerable else None
        ),
        "abstention_accuracy_percent": (
            round(mean(abstention_checks) * 100, 2)
            if abstention_checks else None
        ),
    }


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():
    print("=" * 60)
    print("FINASSIST AI - ANSWER CORRECTNESS EVALUATION")
    print("=" * 60)

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    with ANSWER_RESULTS_PATH.open("r", encoding="utf-8") as file:
        answer_report = json.load(file)

    saved_results = {
        item["id"]: item
        for item in answer_report.get("results", [])
    }

    answerable_items = [
        item for item in dataset
        if not item["should_abstain"]
    ]

    missing_ids = [
        item["id"]
        for item in dataset
        if item["id"] not in saved_results
        or saved_results[item["id"]].get("error") is not None
    ]

    if missing_ids:
        raise ValueError(
            "Missing successful answer evaluations: "
            + ", ".join(missing_ids)
        )

    print(f"Total questions: {len(dataset)}")
    print(f"Answerable questions: {len(answerable_items)}")

    pairs = [
        (
            item["expected_answer"],
            saved_results[item["id"]].get("answer") or "",
        )
        for item in answerable_items
    ]

    print("\nCalculating semantic similarities...")
    similarities = calculate_semantic_similarities(pairs)

    correctness_results = []

    for item, similarity in zip(answerable_items, similarities):
        result = evaluate_answer(
            dataset_item=item,
            answer_result=saved_results[item["id"]],
            semantic_similarity=similarity,
        )
        correctness_results.append(result)

        numeric_coverage = result["numeric_fact_coverage"]

        print(f"\n{result['id']}")
        print(f"Semantic similarity: {similarity:.4f}")

        if numeric_coverage is not None:
            print(
                "Numeric fact coverage: "
                f"{numeric_coverage * 100:.2f}%"
            )

        print(
            "Expected chunk retrieved:",
            result["expected_chunk_retrieved"],
        )
        print(
            "Expected chunk actually cited:",
            result["expected_chunk_cited"],
        )

        if result["missing_numeric_facts"]:
            print(
                "Missing numeric facts:",
                result["missing_numeric_facts"],
            )

    metrics = calculate_metrics(
        answer_results=list(saved_results.values()),
        correctness_results=correctness_results,
        total_questions=len(dataset),
    )

    report = {
        "evaluation_timestamp": datetime.now(timezone.utc).isoformat(),
        "evaluation_method": {
            "semantic_similarity": "BGE-Small cosine similarity",
            "numeric_fact_coverage": (
                "Unit-aware deterministic extraction of currency, "
                "percentages, settlement periods and durations"
            ),
            "expected_chunk_retrieval": (
                "Exact chunk ID comparison against selected sources"
            ),
            "expected_chunk_citation": (
                "Exact chunk ID comparison against sources cited "
                "by the generated answer"
            ),
        },
        "metrics": metrics,
        "results": correctness_results,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("\n" + "=" * 60)
    print("CORRECTNESS EVALUATION SUMMARY")
    print("=" * 60)
    print(json.dumps(metrics, indent=2))
    print("\nReport saved to:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
