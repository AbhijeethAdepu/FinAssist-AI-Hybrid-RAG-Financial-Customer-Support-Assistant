def build_context(
    results: list[dict],
    max_chunks: int = 2,
) -> tuple[str, list[dict]]:
    """
    Build LLM context and structured source references
    from reranked and diversified retrieval results.
    """

    selected_results = results[:max_chunks]

    context_parts = []
    sources = []

    for index, result in enumerate(selected_results, start=1):
        citation_id = f"S{index}"

        metadata = result.get("metadata", {})

        source = metadata.get("source", "Unknown document")
        page_start = metadata.get("page_start")
        page_end = metadata.get("page_end")
        content_type = metadata.get("content_type", "unknown")
        document_code = metadata.get("document_code")

        # Format page information.
        if page_start and page_end and page_start != page_end:
            page_info = f"{page_start}-{page_end}"
        else:
            page_info = str(page_start or "Unknown")

        # Construct a labelled evidence passage.
        context_parts.append(
            f"[{citation_id}]\n"
            f"Source: {source}\n"
            f"Pages: {page_info}\n"
            f"Content type: {content_type}\n"
            f"Document code: {document_code or 'Not available'}\n"
            f"Content:\n{result.get('text', '')}"
        )

        # Keep source metadata separate for the API response.
        sources.append({
            "citation_id": citation_id,
            "source": source,
            "page_start": page_start,
            "page_end": page_end,
            "content_type": content_type,
            "document_code": document_code,
            "chunk_id": result.get("chunk_id"),
        })

    context = "\n\n".join(context_parts)

    return context, sources