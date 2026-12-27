
def diversify_results(
    results: list[dict],
    top_k: int = 5,
    similarity_threshold: float = 0.92,
) -> list[dict]:
    """
    Preserve retrieval ranking without removing distinct FAQ records.

    FAQ answers can look similar while containing different financial
    values, eligibility rules, dates, or conditions.

    Exact duplicate chunk IDs are already handled during hybrid
    retrieval, so answer-text similarity is not a safe reason to
    discard an FAQ here.
    """
    if not results:
        return []

    return results[:top_k]
