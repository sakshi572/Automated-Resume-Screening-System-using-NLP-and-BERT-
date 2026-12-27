"""Resume document parsing and upload validation (PDF, DOCX, TXT up to 5 MB)."""

from __future__ import annotations

import io
from pathlib import Path

import docx
import pdfplumber

from backend.config import ALLOWED_EXTENSIONS, MAX_FILE_SIZE_BYTES


class ResumeParseError(ValueError):
    """Raised when an uploaded file fails validation or cannot be parsed."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


def validate_upload(filename: str, content: bytes) -> str:
    """Validate file extension and size; return normalized lowercase extension."""
    if not filename or not filename.strip():
        raise ResumeParseError("Uploaded file has an empty filename.", status_code=400)

    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise ResumeParseError(
            f"Unsupported file type '{ext or 'none'}' for '{filename}'. "
            f"Allowed types: {allowed}.",
            status_code=400,
        )

    if len(content) == 0:
        raise ResumeParseError(f"File '{filename}' is empty.", status_code=400)

    if len(content) > MAX_FILE_SIZE_BYTES:
        mb = len(content) / (1024 * 1024)
        raise ResumeParseError(
            f"File '{filename}' is {mb:.2f} MB, which exceeds the 5 MB limit.",
            status_code=413,
        )

    return ext


def _extract_pdf(content: bytes, filename: str) -> str:
    try:
        with pdfplumber.open(io.BytesIO(content)) as pdf:
            pages = [page.extract_text() or "" for page in pdf.pages]
        return "\n".join(pages)
    except Exception as exc:
        raise ResumeParseError(
            f"Could not read PDF '{filename}'. The file may be corrupted or encrypted.",
            status_code=400,
        ) from exc


def _extract_docx(content: bytes, filename: str) -> str:
    try:
        document = docx.Document(io.BytesIO(content))
        parts: list[str] = [p.text for p in document.paragraphs if p.text.strip()]
        # Also include text inside tables (common in two-column resumes)
        for table in document.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    parts.append(row_text)
        return "\n".join(parts)
    except Exception as exc:
        raise ResumeParseError(
            f"Could not read DOCX '{filename}'. The file may be corrupted or invalid.",
            status_code=400,
        ) from exc


def _extract_txt(content: bytes, filename: str) -> str:
    # Reject likely binary payloads disguised with a .txt extension
    if b"\x00" in content[:4096]:
        raise ResumeParseError(
            f"File '{filename}' appears to be binary rather than plain text.",
            status_code=400,
        )
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ResumeParseError(f"Could not decode text file '{filename}'.", status_code=400)


def parse_resume_bytes(filename: str, content: bytes) -> str:
    """Validate and extract readable text from PDF, DOCX, or TXT bytes."""
    ext = validate_upload(filename, content)

    if ext == ".pdf":
        text = _extract_pdf(content, filename)
    elif ext == ".docx":
        text = _extract_docx(content, filename)
    else:
        text = _extract_txt(content, filename)

    # Normalize line endings and strip trailing whitespace on each line
    lines = [line.strip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    normalized = "\n".join(line for line in lines if line)

    if not normalized.strip():
        raise ResumeParseError(
            f"No extractable text found in '{filename}'. "
            "If this is a scanned image PDF, please upload a text-based PDF, DOCX, or TXT.",
            status_code=400,
        )

    return normalized
