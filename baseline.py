"""
baseline.py
-----------
Baseline embedding model using a pre-trained sentence-transformer.

Model: all-MiniLM-L6-v2 (384-dim, fast, strong general-purpose baseline).
The model is downloaded once by sentence-transformers and cached locally
(default: ~/.cache/huggingface/). Subsequent calls load from cache.

Dependencies: sentence-transformers, numpy
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)

# Lazy singleton — model is loaded only once per process.
_baseline_model = None
_BASELINE_MODEL_NAME = "all-MiniLM-L6-v2"


# ---------------------------------------------------------------------------
# Model loading (lazy)
# ---------------------------------------------------------------------------


def load_baseline_model():
    """
    Load and return the pre-trained sentence-transformer model.

    Uses a module-level singleton so the model is downloaded/loaded only once,
    even if this function is called multiple times.

    Returns:
        A sentence_transformers.SentenceTransformer instance.
    """
    global _baseline_model  # noqa: PLW0603
    if _baseline_model is None:
        from sentence_transformers import SentenceTransformer  # lazy import

        logger.info(
            "Loading baseline model '%s' (downloads once if not cached) …",
            _BASELINE_MODEL_NAME,
        )
        _baseline_model = SentenceTransformer(_BASELINE_MODEL_NAME)
        logger.info("Baseline model loaded. Embedding dim: %d", _baseline_model.get_sentence_embedding_dimension())
    return _baseline_model


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------


def get_baseline_embedding(text: str, model=None) -> np.ndarray:
    """
    Compute a sentence embedding using the baseline sentence-transformer model.

    Args:
        text:  Input sentence or passage.
        model: Optional pre-loaded SentenceTransformer instance.
               If None, load_baseline_model() is called automatically.

    Returns:
        1-D numpy array of shape (embedding_dim,).
    """
    if model is None:
        model = load_baseline_model()
    # encode() returns np.ndarray by default; squeeze in case of batch dim
    vec = model.encode(text, convert_to_numpy=True)
    return vec.astype(np.float32)


def get_document_embeddings(
    doc_sentences: dict[str, list[str]],
    model=None,
) -> dict[str, np.ndarray]:
    """
    Compute one embedding per document by averaging its sentence embeddings
    using the baseline model.

    Args:
        doc_sentences: Mapping of {filename: [sentence, ...]},
                       from preprocessing.load_document_sentences().
        model:         Optional pre-loaded SentenceTransformer. Auto-loaded if None.

    Returns:
        Mapping of {filename: embedding_vector}.
    """
    if model is None:
        model = load_baseline_model()

    doc_embeddings: dict[str, np.ndarray] = {}
    for fname, sentences in doc_sentences.items():
        if not sentences:
            dim = model.get_sentence_embedding_dimension()
            doc_embeddings[fname] = np.zeros(dim, dtype=np.float32)
            continue
        # Batch encode all sentences for this document at once (faster)
        vecs = model.encode(sentences, convert_to_numpy=True, show_progress_bar=False)
        doc_embeddings[fname] = vecs.mean(axis=0).astype(np.float32)
        logger.info(
            "  %s → baseline embedding shape %s", fname, doc_embeddings[fname].shape
        )
    return doc_embeddings


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    from preprocessing import load_document_sentences

    print("=== Baseline Demo ===\n")
    model = load_baseline_model()
    print(f"Embedding dim: {model.get_sentence_embedding_dimension()}")

    sample = "The court held that the plaintiff had standing to sue."
    vec = get_baseline_embedding(sample, model)
    print(f"Sample embedding shape: {vec.shape}, norm: {np.linalg.norm(vec):.4f}")

    doc_sents = load_document_sentences()
    doc_embs = get_document_embeddings(doc_sents, model)
    print(f"\nDocument embeddings: {len(doc_embs)}")
    for name, emb in doc_embs.items():
        print(f"  {name}: shape={emb.shape}, norm={np.linalg.norm(emb):.4f}")
