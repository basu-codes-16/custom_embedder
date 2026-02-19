"""
embedder.py
-----------
Domain-specific Word2Vec embedder trained on the legal document corpus.

The custom embedder trains a Word2Vec model (gensim) on tokenized sentences
extracted from the PDF corpus, then produces sentence/document embeddings by
mean-pooling the word vectors of known tokens.

Dependencies: gensim, numpy
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
from gensim.models import Word2Vec

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

_DEFAULT_MODEL_PATH = "models/word2vec.bin"
_VECTOR_SIZE = 100   # embedding dimensionality
_WINDOW = 5          # context window
_MIN_COUNT = 1       # include all tokens (small corpus)
_EPOCHS = 50         # training epochs
_WORKERS = 4         # parallel training threads
_SEED = 42


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train_word2vec(
    token_sentences: list[list[str]],
    output_path: str = _DEFAULT_MODEL_PATH,
    vector_size: int = _VECTOR_SIZE,
    window: int = _WINDOW,
    min_count: int = _MIN_COUNT,
    epochs: int = _EPOCHS,
    workers: int = _WORKERS,
    seed: int = _SEED,
) -> Word2Vec:
    """
    Train a Word2Vec model on the given tokenized sentences and save it to disk.

    Args:
        token_sentences: List of token lists, one per sentence.
                         Produced by preprocessing.load_word_tokens().
        output_path:     Path to save the trained model (.bin).
        vector_size:     Dimensionality of word vectors.
        window:          Maximum distance between current and predicted word.
        min_count:       Minimum token frequency to include in vocabulary.
        epochs:          Number of training iterations over the corpus.
        workers:         Number of worker threads for training.
        seed:            Random seed for reproducibility.

    Returns:
        Trained gensim Word2Vec model.
    """
    if not token_sentences:
        raise ValueError("token_sentences is empty — check preprocessing output.")

    # Ensure output directory exists
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Training Word2Vec: %d sentences, vector_size=%d, epochs=%d …",
        len(token_sentences),
        vector_size,
        epochs,
    )

    model = Word2Vec(
        sentences=token_sentences,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        workers=workers,
        epochs=epochs,
        seed=seed,
    )

    model.save(str(out_path))
    logger.info("Model saved to %s", out_path.resolve())
    return model


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_word2vec(model_path: str = _DEFAULT_MODEL_PATH) -> Word2Vec:
    """
    Load a previously trained Word2Vec model from disk.

    Args:
        model_path: Path to the saved .bin model file.

    Returns:
        Loaded gensim Word2Vec model.

    Raises:
        FileNotFoundError: If the model file does not exist.
    """
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"No model found at {path.resolve()}. "
            "Run train_word2vec() first, or pass --retrain to main.py."
        )
    logger.info("Loading Word2Vec model from %s …", path)
    return Word2Vec.load(str(path))


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------


def get_sentence_embedding(text: str, model: Word2Vec) -> np.ndarray:
    """
    Compute a sentence embedding by mean-pooling the Word2Vec vectors of
    known tokens in *text*.

    Out-of-vocabulary (OOV) tokens are silently skipped. If *all* tokens are
    OOV, returns a zero vector of the model's vector size.

    Args:
        text:  Input sentence or passage.
        model: Trained gensim Word2Vec model.

    Returns:
        1-D numpy array of shape (vector_size,).
    """
    import re
    tokens = re.findall(r"[a-z]{2,}", text.lower())
    wv = model.wv
    vectors = [wv[tok] for tok in tokens if tok in wv]
    if not vectors:
        # Return zero vector for fully OOV inputs
        return np.zeros(wv.vector_size, dtype=np.float32)
    return np.mean(vectors, axis=0).astype(np.float32)


def get_document_embeddings(
    doc_sentences: dict[str, list[str]],
    model: Word2Vec,
) -> dict[str, np.ndarray]:
    """
    Compute one embedding per document by averaging its sentence embeddings.

    Args:
        doc_sentences: Mapping of {filename: [sentence, ...]},
                       from preprocessing.load_document_sentences().
        model:         Trained gensim Word2Vec model.

    Returns:
        Mapping of {filename: embedding_vector}.
    """
    doc_embeddings: dict[str, np.ndarray] = {}
    for fname, sentences in doc_sentences.items():
        sent_vecs = [get_sentence_embedding(s, model) for s in sentences]
        if sent_vecs:
            doc_embeddings[fname] = np.mean(sent_vecs, axis=0).astype(np.float32)
        else:
            doc_embeddings[fname] = np.zeros(model.wv.vector_size, dtype=np.float32)
        logger.info(
            "  %s → embedding shape %s", fname, doc_embeddings[fname].shape
        )
    return doc_embeddings


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    from preprocessing import load_word_tokens, load_document_sentences

    print("=== Embedder Demo ===\n")
    tokens = load_word_tokens()
    print(f"Loaded {len(tokens)} token sentences.")

    model = train_word2vec(tokens)
    print(f"Vocabulary size: {len(model.wv)}")

    sample = "The court held that the plaintiff had standing to sue."
    vec = get_sentence_embedding(sample, model)
    print(f"Sample embedding shape: {vec.shape}, norm: {np.linalg.norm(vec):.4f}")

    doc_sents = load_document_sentences()
    doc_embs = get_document_embeddings(doc_sents, model)
    print(f"\nDocument embeddings computed: {len(doc_embs)}")
    for name, emb in doc_embs.items():
        print(f"  {name}: shape={emb.shape}, norm={np.linalg.norm(emb):.4f}")
