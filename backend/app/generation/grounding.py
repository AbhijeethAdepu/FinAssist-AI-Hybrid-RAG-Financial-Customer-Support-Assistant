
import re


ABSTENTION_MESSAGE = (
    "I couldn't find sufficient information in the available "
    "FinBase documents to answer that question."
)


CITATION_PATTERN = re.compile(
    r"\[(S\d+(?:\s*,\s*S\d+)*)\]"
)


def normalize_answer(answer: str) -> str:
    """Normalize whitespace and apostrophes."""

    return " ".join(
        answer.replace("’", "'").split()
    ).casefold()


def extract_citations(answer: str) -> set[str]:
    """Extract individual and grouped citation IDs."""

    cited_ids = set()

    for match in CITATION_PATTERN.findall(answer):
        cited_ids.update(
            citation.strip()
            for citation in match.split(",")
        )

    return cited_ids


def validate_citations(answer: str, sources: list[dict]) -> dict:
    """
    Validate citation references and pure abstention.

    This validates citation structure, not factual entailment.
    """

    if not answer or not answer.strip():
        return {
            "is_valid": False,
            "cited_source_ids": [],
            "invalid_source_ids": [],
            "missing_citation": True,
            "is_abstention": False,
        }

    cited_ids = extract_citations(answer)

    valid_ids = {
        source["citation_id"]
        for source in sources
        if source.get("citation_id")
    }

    invalid_ids = cited_ids - valid_ids

    is_abstention = (
        normalize_answer(answer)
        == normalize_answer(ABSTENTION_MESSAGE)
    )

    missing_citation = (
        not cited_ids and not is_abstention
    )

    return {
        "is_valid": (
            not invalid_ids
            and not missing_citation
        ),
        "cited_source_ids": sorted(cited_ids),
        "invalid_source_ids": sorted(invalid_ids),
        "missing_citation": missing_citation,
        "is_abstention": is_abstention,
    }
