"""
Document loader: extract plain text from PDF, DOCX, and TXT files.
"""
import io
import os
from pathlib import Path


def load_document(file_path: str) -> str:
    """
    Load and return the text content of a document.

    Supported formats: .pdf, .docx, .txt

    Args:
        file_path: Absolute or relative path to the document file.

    Returns:
        Extracted plain text as a single string.

    Raises:
        ValueError: If the file format is not supported.
        FileNotFoundError: If the file does not exist.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {file_path}")

    suffix = path.suffix.lower()

    if suffix == ".txt":
        return _load_txt(path)
    elif suffix == ".pdf":
        return _load_pdf(path)
    elif suffix == ".docx":
        return _load_docx(path)
    else:
        raise ValueError(
            f"Unsupported file format '{suffix}'. "
            "Supported formats: .txt, .pdf, .docx"
        )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _load_txt(path: Path) -> str:
    """Read a plain-text file, trying common encodings."""
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Could not decode text file: {path}")


def _load_pdf(path: Path) -> str:
    """Extract text from all pages of a PDF using pypdf."""
    try:
        import pypdf  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "pypdf is required to load PDF files. "
            "Install it with: pip install pypdf"
        ) from exc

    text_parts: list[str] = []
    with open(path, "rb") as fh:
        reader = pypdf.PdfReader(fh)
        for page in reader.pages:
            page_text = page.extract_text() or ""
            text_parts.append(page_text)

    return "\n".join(text_parts)


def _load_docx(path: Path) -> str:
    """Extract text from a .docx file using python-docx."""
    try:
        import docx  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "python-docx is required to load DOCX files. "
            "Install it with: pip install python-docx"
        ) from exc

    doc = docx.Document(str(path))
    paragraphs = [para.text for para in doc.paragraphs if para.text.strip()]
    return "\n".join(paragraphs)


def load_from_bytes(file_bytes: bytes, filename: str) -> str:
    """
    Load document text directly from bytes (useful for Streamlit file uploader).

    Args:
        file_bytes: Raw file content.
        filename: Original filename, used to determine the format.

    Returns:
        Extracted plain text.
    """
    suffix = Path(filename).suffix.lower()

    if suffix == ".txt":
        for encoding in ("utf-8", "utf-8-sig", "latin-1"):
            try:
                return file_bytes.decode(encoding)
            except UnicodeDecodeError:
                continue
        raise ValueError("Could not decode text file bytes.")

    elif suffix == ".pdf":
        try:
            import pypdf  # type: ignore
        except ImportError as exc:
            raise ImportError("pypdf is required for PDF parsing.") from exc
        reader = pypdf.PdfReader(io.BytesIO(file_bytes))
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    elif suffix == ".docx":
        try:
            import docx  # type: ignore
        except ImportError as exc:
            raise ImportError("python-docx is required for DOCX parsing.") from exc
        doc = docx.Document(io.BytesIO(file_bytes))
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())

    else:
        raise ValueError(
            f"Unsupported file format '{suffix}'. Supported: .txt, .pdf, .docx"
        )
