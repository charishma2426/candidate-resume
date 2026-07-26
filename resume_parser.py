"""
resume_parser.py
Handles extraction of text from PDF and TXT resume files.
"""

import io
import re


def extract_text_from_file(uploaded_file) -> str:
    """
    Extract plain text from an uploaded Streamlit file object.
    Supports PDF and TXT formats.

    Args:
        uploaded_file: Streamlit UploadedFile object

    Returns:
        Cleaned text string extracted from the file.
    """
    filename = uploaded_file.name.lower()

    if filename.endswith(".pdf"):
        return _extract_from_pdf(uploaded_file)
    elif filename.endswith(".txt"):
        return _extract_from_txt(uploaded_file)
    else:
        raise ValueError(f"Unsupported file type: {uploaded_file.name}. Please upload PDF or TXT files.")


def _extract_from_pdf(uploaded_file) -> str:
    """Extract text from a PDF file using pdfplumber."""
    try:
        import pdfplumber

        text_parts = []
        with pdfplumber.open(io.BytesIO(uploaded_file.read())) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)

        raw_text = "\n".join(text_parts)
        return _clean_text(raw_text)

    except ImportError:
        raise ImportError("pdfplumber is required for PDF parsing. Run: pip install pdfplumber")
    except Exception as e:
        raise RuntimeError(f"Failed to extract text from PDF '{uploaded_file.name}': {e}")


def _extract_from_txt(uploaded_file) -> str:
    """Extract text from a plain text file."""
    try:
        raw_bytes = uploaded_file.read()
        # Try UTF-8 first, fall back to latin-1
        try:
            raw_text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            raw_text = raw_bytes.decode("latin-1")

        return _clean_text(raw_text)

    except Exception as e:
        raise RuntimeError(f"Failed to read text file '{uploaded_file.name}': {e}")


def _clean_text(text: str) -> str:
    """
    Normalize and clean extracted resume text.
    - Removes excessive whitespace and special characters
    - Preserves alphanumeric content and punctuation
    """
    if not text:
        return ""

    # Replace multiple newlines/whitespace with single space
    text = re.sub(r"\n+", " ", text)
    text = re.sub(r"\s+", " ", text)

    # Remove non-printable characters
    text = re.sub(r"[^\x20-\x7E]", " ", text)

    return text.strip()


def get_candidate_name(filename: str) -> str:
    """
    Derive a display name from the uploaded filename.
    E.g., 'john_doe_resume.pdf' -> 'John Doe'
    """
    name = filename
    # Remove extension
    for ext in [".pdf", ".txt", ".docx"]:
        name = name.replace(ext, "").replace(ext.upper(), "")

    # Replace separators with spaces
    name = re.sub(r"[_\-\.]+", " ", name)

    # Remove common resume keywords
    name = re.sub(r"\b(resume|cv|curriculum|vitae)\b", "", name, flags=re.IGNORECASE)

    # Title case and strip
    name = name.strip().title()

    return name if name else "Candidate"
