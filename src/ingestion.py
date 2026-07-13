"""
ingestion.py
Handles loading PDF documents, extracting raw text, and cleaning it
for downstream chunking and embedding.
"""

import os
import re
from pypdf import PdfReader


def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extracts raw text from a single PDF file.

    Args:
        pdf_path: Full path to the PDF file.

    Returns:
        A single string containing all extracted text from the PDF.
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found at: {pdf_path}")

    reader = PdfReader(pdf_path)
    full_text = ""

    for page_number, page in enumerate(reader.pages):
        page_text = page.extract_text()
        if page_text:
            full_text += page_text + "\n"

    return full_text


def clean_text(raw_text: str) -> str:
    """
    Cleans extracted PDF text by removing excessive whitespace,
    fixing broken line breaks, and stripping non-printable artifacts
    that commonly appear in PDF extraction.

    Args:
        raw_text: The raw text extracted from a PDF.

    Returns:
        Cleaned text ready for chunking.
    """
    text = raw_text

    # Replace multiple newlines with a single space (PDFs often break
    # sentences mid-line due to column layout)
    text = re.sub(r"\n+", " ", text)

    # Replace multiple spaces/tabs with a single space
    text = re.sub(r"[ \t]+", " ", text)

    # Remove page-number-only artifacts like "12" standing alone
    text = re.sub(r"\s\d{1,4}\s(?=[A-Z])", " ", text)

    # Strip leading/trailing whitespace
    text = text.strip()

    return text


def load_and_clean_pdf(pdf_path: str) -> str:
    """
    Full ingestion pipeline for a single PDF: extract then clean.

    Args:
        pdf_path: Full path to the PDF file.

    Returns:
        Cleaned text string.
    """
    raw_text = extract_text_from_pdf(pdf_path)
    cleaned = clean_text(raw_text)
    return cleaned


def load_all_pdfs_from_folder(folder_path: str) -> dict:
    """
    Loads and cleans every PDF in a given folder.

    Args:
        folder_path: Path to a folder containing PDF files.

    Returns:
        A dictionary mapping filename -> cleaned text.
    """
    documents = {}

    for filename in os.listdir(folder_path):
        if filename.lower().endswith(".pdf"):
            full_path = os.path.join(folder_path, filename)
            print(f"Processing: {filename}")
            documents[filename] = load_and_clean_pdf(full_path)

    return documents


if __name__ == "__main__":
    # Quick manual test when running this file directly
    test_folder = os.path.join("data", "raw_pdfs")
    docs = load_all_pdfs_from_folder(test_folder)

    for name, text in docs.items():
        print(f"\n--- {name} ---")
        print(f"Total characters: {len(text)}")
        print(f"Preview: {text[:300]}...")