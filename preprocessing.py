"""
preprocessing.py
----------------
PDF text extraction, cleaning, and tokenization for legal domain documents.

Dependencies: pdfminer.six, nltk
  One-time NLTK setup: run `import nltk; nltk.download("punkt")` once in Python,
  or uncomment the download calls at the bottom of this file.

Usage:
    python preprocessing.py          # runs demo, prints sentence/token counts
"""

from __future__ import annotations

import os
import re
import logging
from pathlib import Path

import nltk
# nltk.download("punkt")          # uncomment to download tokenizer data once
# nltk.download("punkt_tab")      # newer NLTK versions use punkt_tab

from pdfminer.high_level import extract_text as pdfminer_extract_text
# Fallback alternative (uncomment if pdfminer is unavailable):
#   import fitz  # pymupdf
#   text = "\n".join(page.get_text() for page in fitz.open(pdf_path))

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Heuristic line filters
# ---------------------------------------------------------------------------

_PAGE_PATTERN = re.compile(r"^\s*[Pp]age\s*\d+\s*$")
_PAGE_NUM_PATTERN = re.compile(r"^\s*\d+\s*$")
_SHORT_LINE_THRESHOLD = 4  # strip lines shorter than this many characters


def _is_header_footer(line: str) -> bool:
    """Return True if the line looks like a header, footer, or bare page number."""
    stripped = line.strip()
    if not stripped:
        return True
    if _PAGE_PATTERN.match(stripped):
        return True
    if _PAGE_NUM_PATTERN.match(stripped):
        return True
    if len(stripped) < _SHORT_LINE_THRESHOLD:
        return True
    return False


def _clean_text(raw: str) -> str:
    """
    Remove headers/footers, normalize whitespace, and collapse blank lines.

    Args:
        raw: Raw string extracted from a PDF.

    Returns:
        Cleaned plain text string.
    """
    lines = raw.splitlines()
    kept = [ln for ln in lines if not _is_header_footer(ln)]
    text = " ".join(kept)
    # Collapse multiple spaces / non-breaking spaces
    text = re.sub(r"[ \t\xa0]+", " ", text)
    # Collapse multiple newlines (already joined, but keep for safety)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def load_raw_texts(data_dir: str = "data/") -> dict[str, str]:
    """
    Extract and lightly clean text from all PDFs in *data_dir*.

    Args:
        data_dir: Path to folder containing .pdf files.

    Returns:
        Mapping of {filename: cleaned_text}.
    """
    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"Data directory not found: {data_path.resolve()}")

    results: dict[str, str] = {}
    pdf_files = sorted(data_path.glob("*.pdf"))
    if not pdf_files:
        logger.warning("No PDF files found in %s", data_path)
        return results

    for pdf_path in pdf_files:
        logger.info("Extracting text from %s …", pdf_path.name)
        try:
            raw = pdfminer_extract_text(str(pdf_path))
            results[pdf_path.name] = _clean_text(raw)
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to extract %s: %s", pdf_path.name, exc)

    return results


def load_corpus_sentences(data_dir: str = "data/") -> list[str]:
    """
    Return a flat list of cleaned sentences across all PDFs.

    Suitable for:
    - Generating one embedding per sentence (baseline comparison)
    - Building document-level embeddings by averaging sentence embeddings

    Args:
        data_dir: Path to folder containing .pdf files.

    Returns:
        List of sentence strings.
    """
    raw_texts = load_raw_texts(data_dir)
    sentences: list[str] = []
    for text in raw_texts.values():
        doc_sents = nltk.sent_tokenize(text)
        # Drop very short sentences (likely extraction artifacts)
        doc_sents = [s.strip() for s in doc_sents if len(s.strip()) > 20]
        sentences.extend(doc_sents)
    return sentences


def load_word_tokens(data_dir: str = "data/") -> list[list[str]]:
    """
    Return tokenized word lists, one inner list per sentence, suitable for
    training gensim Word2Vec / FastText.

    Tokenization: lowercase, split on non-alpha characters, drop tokens
    shorter than 2 characters.

    Args:
        data_dir: Path to folder containing .pdf files.

    Returns:
        List of token lists, e.g. [["court", "held", ...], ["plaintiff", ...], ...]
    """
    sentences = load_corpus_sentences(data_dir)
    token_sentences: list[list[str]] = []
    for sent in sentences:
        tokens = re.findall(r"[a-z]{2,}", sent.lower())
        if tokens:
            token_sentences.append(tokens)
    return token_sentences


# ---------------------------------------------------------------------------
# Document-level helpers
# ---------------------------------------------------------------------------


def load_document_sentences(data_dir: str = "data/") -> dict[str, list[str]]:
    """
    Return sentences grouped by source document.

    Useful for computing one embedding per document (by averaging its sentences).

    Args:
        data_dir: Path to folder containing .pdf files.

    Returns:
        Mapping of {filename: [sentence, sentence, ...]}.
    """
    raw_texts = load_raw_texts(data_dir)
    doc_sentences: dict[str, list[str]] = {}
    for filename, text in raw_texts.items():
        sents = nltk.sent_tokenize(text)
        doc_sentences[filename] = [s.strip() for s in sents if len(s.strip()) > 20]
    return doc_sentences


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    print("=== Preprocessing Demo ===\n")

    raw = load_raw_texts()
    print(f"Documents loaded: {len(raw)}")
    for fname, text in raw.items():
        print(f"  {fname}: {len(text):,} characters")

    print()
    sentences = load_corpus_sentences()
    print(f"Total sentences: {len(sentences)}")
    print(f"Sample sentence: {sentences[0][:120]!r}")

    print()
    tokens = load_word_tokens()
    total_tokens = sum(len(t) for t in tokens)
    print(f"Total token lists (sentences): {len(tokens)}")
    print(f"Total tokens across corpus:    {total_tokens:,}")
    print(f"Sample tokens: {tokens[0][:15]}")
