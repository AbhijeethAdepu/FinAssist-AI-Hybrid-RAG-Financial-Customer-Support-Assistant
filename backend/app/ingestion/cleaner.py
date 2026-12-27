
import re


def normalize_currency(text: str) -> str:
    """
    Replace the extracted currency placeholder 'I' with ₹
    only when it appears immediately before a number.
    """
    return re.sub(r"\bI(?=\d)", "₹", text)


def normalize_whitespace(text: str) -> str:
    """
    Normalize spaces and remove excessive blank lines
    while preserving meaningful line breaks.
    """
    lines = text.splitlines()
    cleaned_lines = []

    for line in lines:
        line = re.sub(r"[ \t]+", " ", line).strip()

        # Keep at most one consecutive blank line.
        if not line and cleaned_lines and not cleaned_lines[-1]:
            continue

        cleaned_lines.append(line)

    return "\n".join(cleaned_lines).strip()


def clean_text(raw_text: str) -> str:
    """
    Apply all text-cleaning operations.
    The original raw_text remains unchanged.
    """
    text = normalize_currency(raw_text)
    text = normalize_whitespace(text)

    return text
