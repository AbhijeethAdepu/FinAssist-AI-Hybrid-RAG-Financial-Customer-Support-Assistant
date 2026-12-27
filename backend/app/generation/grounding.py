
import re


# Supports both [S1] and combined citations such as [S1, S2].
CITATION_PATTERN = re.compile(
    r"\[(S\d+(?:\s*,\s*S\d+)*)\]"
)

ABSTENTION_PHRASES = [
    "i couldn't find sufficient information",
    "i could not find sufficient information",
    "not available in the provided documents",
    "not found in the available documents",
]


def extract_citations(answer: str) -> set[str]:
    """
    Extract citation IDs from a generated answer.

    Supports:
        [S1]
        [S1, S2]
        [S1, S2, S3]
    """

    cited_ids = set()

    for match in CITATION_PATTERN.findall(answer):
        cited_ids.update(
            citation.strip()
            for citation in match.split(",")
        )

    return cited_ids


def validate_citations(answer: str, sources: list[dict]) -> dict:
    """
    Validate generated citations against retrieved source references.

    Checks:
    1. All cited IDs exist in retrieved sources.
    2. Non-abstention answers contain at least one citation.
    3. Abstention responses are allowed without citations.

    Note:
    This validates citation references, not factual entailment.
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

    is_abstention = any(
        phrase in answer.lower()
        for phrase in ABSTENTION_PHRASES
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
