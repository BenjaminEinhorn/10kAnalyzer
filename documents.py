"""Extract source passages without losing PDF page references."""

import re
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

MAX_FILE_BYTES = 25 * 1024 * 1024
MAX_PDF_PAGES = 1500
MAX_TEXT_CHARS = 5_000_000
SUPPORTED_TYPES = {".pdf", ".txt", ".md"}


class DocumentError(ValueError):
    pass


def chunks_from_text(text, page=None):
    text = " ".join(text.split())
    start = 0
    while start < len(text):
        end = min(start + 900, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + 680, end)
            if boundary != -1:
                end = boundary
        yield page, text[start:end].strip()
        if end == len(text):
            break
        overlap_boundary = text.find(" ", end - 130, end)
        start = overlap_boundary + 1 if overlap_boundary != -1 else end - 130


def extract_document(name, data):
    extension = Path(name).suffix.lower()
    if extension not in SUPPORTED_TYPES:
        raise DocumentError("Choose a PDF, TXT, or Markdown file.")
    if len(data) > MAX_FILE_BYTES:
        raise DocumentError("Choose a file under 25 MB.")
    try:
        if extension == ".pdf":
            chunks = []
            total_chars = 0
            pdf = PdfReader(BytesIO(data))
            if pdf.is_encrypted:
                raise DocumentError("This PDF is locked. Upload an unlocked copy.")
            if len(pdf.pages) > MAX_PDF_PAGES:
                raise DocumentError("Split this PDF into files of 1,500 pages or fewer.")
            for page, pdf_page in enumerate(pdf.pages, 1):
                text = pdf_page.extract_text() or ""
                total_chars += len(text)
                if total_chars > MAX_TEXT_CHARS:
                    raise DocumentError("Split this large document into smaller files.")
                chunks.extend(chunks_from_text(text, page))
        else:
            if data.startswith((b"\xff\xfe", b"\xfe\xff")):
                text = data.decode("utf-16")
            else:
                text = data.decode("utf-8-sig")
            if len(text) > MAX_TEXT_CHARS:
                raise DocumentError("Split this large document into smaller files.")
            if re.search(r"[\x00-\x08\x0e-\x1f]", text):
                raise DocumentError("This file contains unreadable text.")
            chunks = list(chunks_from_text(text))
    except UnicodeDecodeError as error:
        raise DocumentError("Save the file as UTF-8 text and try again.") from error
    except (PdfReadError, OSError, ValueError, TypeError, NotImplementedError) as error:
        if isinstance(error, DocumentError):
            raise
        raise DocumentError("This PDF could not be read. Try a new export.") from error
    if not any(re.search(r"[^\W_]", content) for _, content in chunks):
        raise DocumentError("No readable text found. For scanned PDFs, run OCR before uploading.")
    return chunks
