
import re

from app.ingestion.cleaner import clean_text
from app.ingestion.table_schemas import normalize_cell
from app.ingestion.table_tracker import track_document_tables


SECTION_PATTERN = re.compile(
    r"^Section\s+(\d+)\s*:\s*(.+?)\s*$"
)

ANNEXURE_PATTERN = re.compile(
    r"^Section\s+[A-Z0-9]+-EXT-\d+\s*:",
    re.IGNORECASE,
)


def chunk_policy_sections(document: dict) -> list[dict]:
    """
    Extract complete policy sections across PDF pages.

    Excludes FAQ directory headings and annexures.
    Preserves source page information.
    """

    chunks = []
    current_section = None

    def save_current_section():
        if current_section is None:
            return

        text = "\n".join(current_section["lines"]).strip()

        if not text:
            return

        chunks.append({
            "text": text,
            "metadata": {
                "source": document["source"],
                "content_type": "policy",
                "section_number": current_section["number"],
                "section_title": current_section["title"],
                "page_start": current_section["page_start"],
                "page_end": current_section["page_end"],
            },
        })

    for page in document["pages"]:
        page_number = page["page_number"]
        cleaned_text = clean_text(page["text"])

        for line in cleaned_text.splitlines():
            line = line.strip()

            if not line:
                continue

            # Annexures are handled separately.
            if ANNEXURE_PATTERN.match(line):
                save_current_section()
                current_section = None
                continue

            match = SECTION_PATTERN.match(line)

            if match:
                save_current_section()

                section_number = int(match.group(1))
                section_title = match.group(2).strip()

                # FAQ directory is not a policy section.
                if "FAQ Directory" in section_title:
                    current_section = None
                    continue

                current_section = {
                    "number": section_number,
                    "title": section_title,
                    "page_start": page_number,
                    "page_end": page_number,
                    "lines": [line],
                }

                continue

            # Add content only after a policy section begins.
            if current_section is not None:
                current_section["lines"].append(line)
                current_section["page_end"] = page_number

    save_current_section()

    return chunks


FAQ_PATTERN = re.compile(
    r"^[ \t]*(Q\d{3}):\s*(.*)$"
)


def chunk_faqs(document: dict) -> list[dict]:
    """
    Extract complete FAQ records across PDF pages.
    Each FAQ becomes one independent chunk.
    """

    chunks = []
    current_faq = None
    faq_started = False

    def save_current_faq():
        if current_faq is None:
            return

        text = "\n".join(current_faq["lines"]).strip()

        chunks.append({
            "text": text,
            "metadata": {
                "source": document["source"],
                "content_type": "faq",
                "question_id": current_faq["question_id"],
                "page_start": current_faq["page_start"],
                "page_end": current_faq["page_end"],
            },
        })

    for page in document["pages"]:
        page_number = page["page_number"]
        cleaned_text = clean_text(page["text"])

        for line in cleaned_text.splitlines():
            line = line.strip()

            if not line:
                continue

            if ANNEXURE_PATTERN.match(line):
                save_current_faq()
                return chunks

            match = FAQ_PATTERN.match(line)

            if match:
                faq_started = True
                save_current_faq()

                current_faq = {
                    "question_id": match.group(1),
                    "page_start": page_number,
                    "page_end": page_number,
                    "lines": [line],
                }
                continue

            if faq_started and current_faq is not None:
                current_faq["lines"].append(line)
                current_faq["page_end"] = page_number

    save_current_faq()
    return chunks


def chunk_tables(document: dict) -> list[dict]:
    """
    Convert extracted financial tables into searchable text chunks.

    Each table becomes one chunk.
    Original extracted rows are not modified.
    """

    tracked_tables = track_document_tables(document)
    chunks = []

    for table in tracked_tables:
        rows = table["rows"]

        if not rows:
            continue

        table_type = table["table_type"]
        headers = table["headers"]

        # Remove the header row only when it is an actual
        # recognized header, not when it is a data continuation.
        data_rows = rows

        if headers and not table["is_continuation"]:
            first_row = [
                normalize_cell(cell)
                for cell in rows[0]
            ]

            if first_row == headers:
                data_rows = rows[1:]

        if not data_rows:
            continue

        formatted_rows = []
        validation_warnings = []

        for row_index, row in enumerate(data_rows, start=1):
            normalized_row = [
                normalize_cell(cell)
                for cell in row
            ]

            if not any(normalized_row):
                continue

            if headers and len(normalized_row) != len(headers):
                validation_warnings.append(
                    f"Row {row_index}: expected {len(headers)} "
                    f"columns, found {len(normalized_row)}."
                )

            fields = []

            for column_index, value in enumerate(normalized_row):
                if headers and column_index < len(headers):
                    column_name = headers[column_index]
                else:
                    column_name = f"Column {column_index + 1}"

                fields.append(f"{column_name}: {value}")

            formatted_rows.append(
                " | ".join(fields)
            )

        if not formatted_rows:
            continue

        table_text = (
            f"Document: {document['source']}\n"
            f"Table Type: {table_type}\n"
            f"Page: {table['page_number']}\n\n"
            + "\n".join(formatted_rows)
        )

        chunks.append({
            "text": table_text,
            "metadata": {
                "source": document["source"],
                "content_type": "table",
                "table_type": table_type,
                "table_index": table["table_index"],
                "page_start": table["page_number"],
                "page_end": table["page_number"],
                "row_count": len(formatted_rows),
                "is_continuation": table["is_continuation"],
                "headers": headers,
                "validation_warnings": validation_warnings,
            },
        })

    return chunks
