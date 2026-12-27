
from app.ingestion.table_schemas import (
    TABLE_SCHEMAS,
    recognize_table,
    normalize_cell,
)


def track_document_tables(document: dict) -> list[dict]:
    """
    Recognize tables and identify reliable cross-page continuations.

    Original extracted rows are preserved.
    Continuation recognition uses the immediately preceding page's
    last recognized table schema.
    """

    tracked_tables = []

    previous_page_number = None
    previous_page_last_schema = None

    for page in document["pages"]:
        page_number = page["page_number"]
        page_last_schema = None

         

        for table in page["tables"]:
            rows = table["rows"]

            # First attempt normal, stateless table recognition.
            result = recognize_table(rows)

            # If unknown, check whether this is a valid continuation.
            if (
                result["table_type"] == "unknown"
                and table["table_index"] == 1
                and previous_page_number == page_number - 1
                and previous_page_last_schema is not None
                and rows
            ):
                schema = TABLE_SCHEMAS[previous_page_last_schema]

                expected_columns = len(schema["headers"])
                continuation_values = schema.get(
                    "continuation_first_column_values", []
                )

                actual_columns = len(rows[0])

                first_column_values = [
                    normalize_cell(row[0])
                    for row in rows
                    if row
                ]

                valid_column_count = (
                    actual_columns == expected_columns
                    and all(
                        len(row) == expected_columns
                        for row in rows
                    )
                )

                valid_continuation_values = (
                    bool(first_column_values)
                    and all(
                        value in continuation_values
                        for value in first_column_values
                    )
                )

                if (
                    valid_column_count
                    and valid_continuation_values
                ):
                    result = {
                        "table_type": previous_page_last_schema,
                        "headers": schema["headers"],
                        "is_continuation": True,
                    }

            table_result = {
                "source": document["source"],
                "page_number": page_number,
                "table_index": table["table_index"],
                "rows": rows,
                **result,
            }

            tracked_tables.append(table_result)

            # Remember the classification of the last table on this page.
            page_last_schema = (
                result["table_type"]
                if result["table_type"] != "unknown"
                else None
            )

         

        # Carry context only from the immediately preceding page.
        previous_page_number = page_number
        previous_page_last_schema = page_last_schema

    return tracked_tables
