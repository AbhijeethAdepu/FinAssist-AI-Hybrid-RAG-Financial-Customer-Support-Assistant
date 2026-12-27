
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import sys
from pathlib import Path

# Add backend directory to Python's module search path.
ROOT_DIR = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT_DIR / "backend"

sys.path.insert(0, str(BACKEND_DIR))

from app.services.rag_service import answer_question
from app.retrieval.dense import get_qdrant_client


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

DATASET_PATH = ROOT_DIR / "evaluation" / "dataset.json"
OUTPUT_PATH = (
    ROOT_DIR
    / "evaluation"
    / "results"
    / "answer_evaluation_results.json"
)

MAX_ATTEMPTS = 4
REQUEST_DELAY_SECONDS = 5


# --------------------------------------------------
# GEMINI RETRY HANDLER
# --------------------------------------------------

def call_with_retry(question: str, max_attempts: int = MAX_ATTEMPTS) -> dict:
    """
    Retry temporary Gemini API failures.

    Handles:
    - 429: Rate limit / quota errors
    - 503: Model temporarily unavailable
    """

    for attempt in range(max_attempts):
        try:
            return answer_question(question)

        except Exception as exc:
            message = str(exc)

            is_rate_limited = "429" in message
            is_unavailable = "503" in message

            if not (is_rate_limited or is_unavailable):
                raise

            if attempt == max_attempts - 1:
                raise

            if is_rate_limited:
                match = re.search(
                    r"retry in ([\d.]+)s",
                    message,
                    re.IGNORECASE,
                )

                delay = float(match.group(1)) + 2 if match else 35

            else:
                delay = 10 * (attempt + 1)

            print(
                f"Temporary API error "
                f"({ '429' if is_rate_limited else '503' }). "
                f"Retrying in {delay:.1f} seconds..."
            )

            time.sleep(delay)

    raise RuntimeError("Maximum retry attempts exceeded.")


# --------------------------------------------------
# DATASET LOADING
# --------------------------------------------------

def load_dataset() -> list[dict]:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {DATASET_PATH}"
        )

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    if not isinstance(dataset, list):
        raise ValueError("Evaluation dataset must be a JSON list.")

    return dataset


# --------------------------------------------------
# SINGLE QUESTION EVALUATION
# --------------------------------------------------

def evaluate_question(item: dict) -> dict:
    question_id = item["id"]
    question = item["question"]
    should_abstain = item["should_abstain"]

    start_time = time.perf_counter()

    try:
        response = call_with_retry(question)

        latency = time.perf_counter() - start_time

        answer = response.get("answer", "")
        sources = response.get("sources", [])
        grounding = response.get("grounding", {})
        retrieval = response.get("retrieval", {})

        actual_abstention = grounding.get("is_abstention", False)

        # Check whether the system abstained correctly.
        abstention_correct = (
            actual_abstention == should_abstain
        )

        # Check whether the expected document was retrieved.
        expected_document = item.get("expected_document")

        expected_document_found = (
            any(
                source.get("source") == expected_document
                for source in sources
            )
            if not should_abstain
            else None
        )

        # Citation validity is applicable to answerable questions.
        citation_valid = (
            grounding.get("is_valid", False)
            if not should_abstain
            else None
        )

        return {
            "id": question_id,
            "question": question,
            "should_abstain": should_abstain,
            "answer": answer,
            "sources": sources,
            "grounding": grounding,
            "retrieval": retrieval,
            "latency_seconds": round(latency, 3),
            "abstention_correct": abstention_correct,
            "expected_document_found": expected_document_found,
            "citation_valid": citation_valid,
            "error": None,
        }

    except Exception as exc:
        latency = time.perf_counter() - start_time

        return {
            "id": question_id,
            "question": question,
            "should_abstain": should_abstain,
            "answer": None,
            "sources": [],
            "grounding": {},
            "retrieval": {},
            "latency_seconds": round(latency, 3),
            "abstention_correct": None,
            "expected_document_found": None,
            "citation_valid": None,
            "error": str(exc),
        }


# --------------------------------------------------
# CHECKPOINT SAVING
# --------------------------------------------------

def save_checkpoint(results: list[dict]) -> None:
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report = {
        "evaluation_timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "results": results,
    }

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=2,
            ensure_ascii=False,
        )


# --------------------------------------------------
# RESUME PREVIOUS EVALUATION
# --------------------------------------------------

def load_previous_results() -> dict:
    """
    Load successful previous results.

    Failed questions are retried.
    """

    if not OUTPUT_PATH.exists():
        return {}

    try:
        with OUTPUT_PATH.open("r", encoding="utf-8") as file:
            previous_report = json.load(file)

        previous_results = {
            item["id"]: item
            for item in previous_report.get("results", [])
            if item.get("error") is None
        }

        return previous_results

    except (json.JSONDecodeError, OSError, KeyError) as exc:
        print(f"Could not load previous results: {exc}")
        print("Starting a fresh evaluation.")
        return {}


# --------------------------------------------------
# FINAL METRICS
# --------------------------------------------------

def calculate_metrics(
    results: list[dict],
    total_dataset_questions: int,
) -> dict:

    successful = [
        result
        for result in results
        if result.get("error") is None
    ]

    failed = [
        result
        for result in results
        if result.get("error") is not None
    ]

    answerable = [
        result
        for result in successful
        if not result["should_abstain"]
    ]

    unanswerable = [
        result
        for result in successful
        if result["should_abstain"]
    ]

    def percentage(values: list[bool]) -> float | None:
        if not values:
            return None

        return round(
            sum(values) / len(values) * 100,
            2,
        )

    abstention_values = [
        result["abstention_correct"]
        for result in successful
        if result["abstention_correct"] is not None
    ]

    citation_values = [
        result["citation_valid"]
        for result in answerable
        if result["citation_valid"] is not None
    ]

    document_values = [
        result["expected_document_found"]
        for result in answerable
        if result["expected_document_found"] is not None
    ]

    latencies = [
        result["latency_seconds"]
        for result in successful
    ]

    return {
        "total_dataset_questions": total_dataset_questions,
        "successful_questions": len(successful),
        "failed_questions": len(failed),
        "completion_percent": round(
            len(successful) / total_dataset_questions * 100,
            2,
        ) if total_dataset_questions else 0,

        "answerable_questions_evaluated": len(answerable),
        "unanswerable_questions_evaluated": len(unanswerable),

        "abstention_accuracy_percent": percentage(
            abstention_values
        ),

        "citation_validity_percent": percentage(
            citation_values
        ),

        "expected_document_coverage_percent": percentage(
            document_values
        ),

        "average_latency_seconds": round(
            sum(latencies) / len(latencies),
            3,
        ) if latencies else None,

        "total_latency_seconds": round(
            sum(latencies),
            3,
        ),

        "failed_question_ids": [
            result["id"] for result in failed
        ],
    }


# --------------------------------------------------
# MAIN EVALUATION PIPELINE
# --------------------------------------------------

def main():

    dataset = load_dataset()

    previous_results = load_previous_results()

    print("=" * 60)
    print("FINASSIST AI - ANSWER EVALUATION")
    print("=" * 60)

    print(f"Total dataset questions: {len(dataset)}")
    print(
        "Previously successful questions:",
        len(previous_results),
    )

    results = list(previous_results.values())

    try:
        for index, item in enumerate(dataset, start=1):

            question_id = item["id"]

            if question_id in previous_results:
                print(
                    f"\n[{index}/{len(dataset)}] "
                    f"Skipping {question_id} "
                    "(already evaluated successfully)"
                )
                continue

            print(
                f"\n[{index}/{len(dataset)}] "
                f"Evaluating: {question_id}"
            )

            print(f"Question: {item['question']}")

            # Avoid sending requests too quickly.
            time.sleep(REQUEST_DELAY_SECONDS)

            result = evaluate_question(item)

            results.append(result)

            if result["error"] is None:

                print(
                    f"Status: SUCCESS "
                    f"({result['latency_seconds']} sec)"
                )

                print(
                    "Abstention:",
                    "PASS" if result["abstention_correct"] else "FAIL",
                )

                if result["citation_valid"] is not None:
                    print(
                        "Citation:",
                        "PASS" if result["citation_valid"] else "FAIL",
                    )

                if result["expected_document_found"] is not None:
                    print(
                        "Expected document:",
                        "PASS" if result["expected_document_found"] else "FAIL",
                    )

                previous_results[question_id] = result

            else:
                print("Status: FAILED")
                print("Error:", result["error"])

            # Save progress after every question.
            save_checkpoint(results)

    finally:
        # Close the persistent local Qdrant client.
        client = get_qdrant_client()
        client.close()
        get_qdrant_client.cache_clear()

    # --------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------

    # Keep report results in dataset order.
    results_by_id = {
        result["id"]: result
        for result in results
    }

    ordered_results = [
        results_by_id[item["id"]]
        for item in dataset
        if item["id"] in results_by_id
    ]

    metrics = calculate_metrics(
        results=ordered_results,
        total_dataset_questions=len(dataset),
    )

    final_report = {
        "evaluation_timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "metrics": metrics,
        "results": ordered_results,
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            final_report,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("\n" + "=" * 60)
    print("FINAL EVALUATION SUMMARY")
    print("=" * 60)

    print(json.dumps(metrics, indent=2))

    print("\nReport saved to:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
