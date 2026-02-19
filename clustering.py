"""
clustering.py
-------------
Clustering and separation metrics for embedding vectors.

Runs K-Means on embedding matrices and evaluates cluster quality using the
silhouette score. Also persists cluster label assignments to CSV.

Dependencies: scikit-learn, numpy, pandas
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

logger = logging.getLogger(__name__)

_DEFAULT_N_CLUSTERS = 3
_RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------


def run_kmeans(
    embeddings: np.ndarray,
    n_clusters: int = _DEFAULT_N_CLUSTERS,
    random_state: int = _RANDOM_STATE,
) -> tuple[np.ndarray, KMeans]:
    """
    Fit K-Means on an embedding matrix.

    Args:
        embeddings:    2-D array of shape (n_samples, embedding_dim).
        n_clusters:    Number of clusters k.
        random_state:  Random seed for reproducibility.

    Returns:
        Tuple of (labels, kmeans_object):
            labels       — 1-D int array of shape (n_samples,)
            kmeans_object — fitted sklearn KMeans instance
    """
    if embeddings.ndim != 2:
        raise ValueError(
            f"embeddings must be 2-D (n_samples, dim), got shape {embeddings.shape}"
        )
    n_samples = embeddings.shape[0]
    if n_clusters > n_samples:
        logger.warning(
            "n_clusters=%d > n_samples=%d; reducing to n_samples.",
            n_clusters,
            n_samples,
        )
        n_clusters = n_samples

    logger.info(
        "Running K-Means: n_clusters=%d, n_samples=%d, dim=%d …",
        n_clusters,
        n_samples,
        embeddings.shape[1],
    )
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init="auto")
    kmeans.fit(embeddings)
    labels = kmeans.labels_
    return labels, kmeans


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def compute_silhouette(embeddings: np.ndarray, labels: np.ndarray) -> float:
    """
    Compute the silhouette score for a clustering result.

    Higher is better (range: -1 to 1). Requires at least 2 unique labels
    and at least 2 samples.

    Args:
        embeddings: 2-D array of shape (n_samples, dim).
        labels:     1-D int array of cluster assignments.

    Returns:
        Silhouette score as a float.
    """
    unique_labels = np.unique(labels)
    if len(unique_labels) < 2:
        logger.warning(
            "Only %d unique cluster label(s) — silhouette score undefined; returning -1.",
            len(unique_labels),
        )
        return -1.0
    score = silhouette_score(embeddings, labels)
    logger.info("Silhouette score: %.4f", score)
    return float(score)


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def save_cluster_labels(
    doc_names: list[str],
    labels: np.ndarray,
    tag: str = "custom",
    output_dir: str = "outputs/",
) -> Path:
    """
    Save cluster label assignments to a CSV file.

    Args:
        doc_names:   List of document identifiers (filenames or indices).
        labels:      1-D array of cluster labels aligned with doc_names.
        tag:         Short tag to distinguish custom vs baseline in filename.
        output_dir:  Directory to write the CSV into.

    Returns:
        Path to the saved CSV file.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    csv_path = out_path / f"cluster_labels_{tag}.csv"

    df = pd.DataFrame({"document": doc_names, "cluster": labels})
    df.to_csv(csv_path, index=False)
    logger.info("Cluster labels saved to %s", csv_path.resolve())
    return csv_path


# ---------------------------------------------------------------------------
# Convenience wrapper
# ---------------------------------------------------------------------------


def cluster_and_score(
    embeddings: np.ndarray,
    doc_names: list[str],
    n_clusters: int = _DEFAULT_N_CLUSTERS,
    tag: str = "custom",
    output_dir: str = "outputs/",
) -> dict:
    """
    Run K-Means, compute silhouette score, save labels CSV, and return a
    summary dict.

    Args:
        embeddings:  2-D array of shape (n_docs, dim).
        doc_names:   List of document identifiers (length == n_docs).
        n_clusters:  Number of clusters.
        tag:         Label for output file naming ('custom' or 'baseline').
        output_dir:  Directory for CSV output.

    Returns:
        Dict with keys: 'labels', 'kmeans', 'silhouette', 'csv_path'.
    """
    labels, kmeans = run_kmeans(embeddings, n_clusters=n_clusters)
    silhouette = compute_silhouette(embeddings, labels)
    csv_path = save_cluster_labels(doc_names, labels, tag=tag, output_dir=output_dir)
    return {
        "labels": labels,
        "kmeans": kmeans,
        "silhouette": silhouette,
        "csv_path": str(csv_path),
    }


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    print("=== Clustering Demo (synthetic data) ===\n")
    rng = np.random.default_rng(42)
    # Simulate 5 documents with 100-dim embeddings
    fake_embs = rng.standard_normal((5, 100)).astype(np.float32)
    doc_names = [f"doc_{i}" for i in range(5)]

    result = cluster_and_score(fake_embs, doc_names, n_clusters=2, tag="demo")
    print(f"Labels:     {result['labels']}")
    print(f"Silhouette: {result['silhouette']:.4f}")
    print(f"CSV saved:  {result['csv_path']}")
