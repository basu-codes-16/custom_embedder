"""
evaluation.py
-------------
Evaluation utilities: nearest-neighbor comparison, 2-D cluster visualization,
and metrics report serialization.

Produces:
  outputs/clusters_custom.png   — 2-D scatter plot (custom embedder)
  outputs/clusters_baseline.png — 2-D scatter plot (baseline embedder)
  outputs/metrics.json          — silhouette scores + metadata

Dependencies: matplotlib, scikit-learn, numpy, pandas
Optional:     umap-learn (falls back to PCA if unavailable)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 2-D Projection helpers
# ---------------------------------------------------------------------------


def _reduce_to_2d(embeddings: np.ndarray, method: str = "pca") -> np.ndarray:
    """
    Reduce high-dimensional embeddings to 2-D for visualization.

    Args:
        embeddings: Array of shape (n_samples, dim).
        method:     'pca' (always available) or 'umap' (requires umap-learn).

    Returns:
        Array of shape (n_samples, 2).
    """
    n_samples = embeddings.shape[0]

    if method == "umap":
        try:
            import umap  # noqa: PLC0415
            reducer = umap.UMAP(n_components=2, random_state=42)
            return reducer.fit_transform(embeddings)
        except ImportError:
            logger.warning("umap-learn not installed — falling back to PCA.")

    # PCA: handle case where n_samples < 2 (can't do much)
    n_components = min(2, n_samples, embeddings.shape[1])
    pca = PCA(n_components=n_components, random_state=42)
    reduced = pca.fit_transform(embeddings)
    # Pad to 2 columns if needed (e.g., only 1 sample)
    if reduced.shape[1] < 2:
        pad = np.zeros((n_samples, 2 - reduced.shape[1]), dtype=np.float32)
        reduced = np.hstack([reduced, pad])
    return reduced


# ---------------------------------------------------------------------------
# Nearest-neighbor comparison
# ---------------------------------------------------------------------------


def compare_embeddings_matrix(
    custom_embeddings: np.ndarray,
    baseline_embeddings: np.ndarray,
    doc_names: list[str],
    n_neighbors: int = 3,
) -> None:
    """
    Print nearest-neighbor comparisons between custom and baseline embeddings
    for each document.

    For each document, shows its top-k nearest neighbors under the custom model
    and under the baseline model, using cosine similarity.

    Args:
        custom_embeddings:   Array of shape (n_docs, custom_dim).
        baseline_embeddings: Array of shape (n_docs, baseline_dim).
        doc_names:           List of document labels (length == n_docs).
        n_neighbors:         How many nearest neighbors to display per document.
    """
    n_docs = len(doc_names)
    # Clamp to avoid requesting more neighbors than documents
    k = min(n_neighbors, n_docs - 1)

    custom_sim = cosine_similarity(custom_embeddings)
    baseline_sim = cosine_similarity(baseline_embeddings)

    print("\n=== Nearest-Neighbor Comparison ===\n")
    for i, name in enumerate(doc_names):
        # Exclude self (set diagonal to -inf)
        custom_row = custom_sim[i].copy()
        baseline_row = baseline_sim[i].copy()
        custom_row[i] = -np.inf
        baseline_row[i] = -np.inf

        top_custom = np.argsort(custom_row)[::-1][:k]
        top_baseline = np.argsort(baseline_row)[::-1][:k]

        custom_nn = [f"{doc_names[j]} ({custom_sim[i, j]:.3f})" for j in top_custom]
        baseline_nn = [
            f"{doc_names[j]} ({baseline_sim[i, j]:.3f})" for j in top_baseline
        ]

        print(f"Document: {name}")
        print(f"  Custom   top-{k}: {', '.join(custom_nn)}")
        print(f"  Baseline top-{k}: {', '.join(baseline_nn)}")
        print()


# ---------------------------------------------------------------------------
# 2-D scatter plot
# ---------------------------------------------------------------------------


def plot_clusters_2d(
    embeddings: np.ndarray,
    labels: np.ndarray,
    doc_names: list[str],
    title: str = "Document Clusters",
    outpath: str = "outputs/clusters.png",
    method: str = "pca",
) -> Path:
    """
    Save a 2-D PCA/UMAP scatter plot of cluster assignments.

    Each point represents one document, colored by its cluster label.
    Points are annotated with their document name.

    Args:
        embeddings: 2-D array of shape (n_docs, dim).
        labels:     1-D int array of cluster labels.
        doc_names:  List of document identifiers.
        title:      Plot title.
        outpath:    File path to save the PNG.
        method:     Dimensionality reduction method ('pca' or 'umap').

    Returns:
        Path to the saved PNG file.
    """
    out = Path(outpath)
    out.parent.mkdir(parents=True, exist_ok=True)

    reduced = _reduce_to_2d(embeddings, method=method)

    fig, ax = plt.subplots(figsize=(8, 6))
    unique_labels = np.unique(labels)
    cmap = plt.get_cmap("tab10")

    for cluster_id in unique_labels:
        mask = labels == cluster_id
        ax.scatter(
            reduced[mask, 0],
            reduced[mask, 1],
            label=f"Cluster {cluster_id}",
            color=cmap(cluster_id),
            s=120,
            alpha=0.85,
            edgecolors="white",
            linewidths=0.5,
        )

    # Annotate each point with the document name
    for i, name in enumerate(doc_names):
        short_name = Path(name).stem[:20]  # truncate long PDF names
        ax.annotate(
            short_name,
            (reduced[i, 0], reduced[i, 1]),
            fontsize=7,
            textcoords="offset points",
            xytext=(5, 5),
        )

    ax.set_title(title, fontsize=13)
    ax.set_xlabel(f"{method.upper()} dim 1")
    ax.set_ylabel(f"{method.upper()} dim 2")
    ax.legend(loc="best", fontsize=9)
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close(fig)
    logger.info("Cluster plot saved to %s", out.resolve())
    return out


# ---------------------------------------------------------------------------
# Cosine similarity heatmap
# ---------------------------------------------------------------------------


def plot_similarity_heatmap(
    embeddings: np.ndarray,
    doc_names: list[str],
    title: str = "Cosine Similarity Heatmap",
    outpath: str = "outputs/similarity_heatmap.png",
) -> Path:
    """
    Save a cosine similarity heatmap for the document embedding matrix.

    Args:
        embeddings: 2-D array of shape (n_docs, dim).
        doc_names:  List of document names for axis labels.
        title:      Plot title.
        outpath:    File path to save the PNG.

    Returns:
        Path to the saved PNG file.
    """
    out = Path(outpath)
    out.parent.mkdir(parents=True, exist_ok=True)

    sim = cosine_similarity(embeddings)
    short_names = [Path(n).stem[:18] for n in doc_names]

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(sim, cmap="YlOrRd", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, label="Cosine similarity")

    ax.set_xticks(range(len(short_names)))
    ax.set_yticks(range(len(short_names)))
    ax.set_xticklabels(short_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(short_names, fontsize=8)

    # Annotate cells with values
    for i in range(len(short_names)):
        for j in range(len(short_names)):
            ax.text(j, i, f"{sim[i, j]:.2f}", ha="center", va="center", fontsize=7)

    ax.set_title(title, fontsize=12)
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close(fig)
    logger.info("Similarity heatmap saved to %s", out.resolve())
    return out


# ---------------------------------------------------------------------------
# Metrics report
# ---------------------------------------------------------------------------


def save_metrics_report(
    metrics: dict,
    outpath: str = "outputs/metrics.json",
) -> Path:
    """
    Serialize a metrics dictionary to a JSON file.

    Args:
        metrics: Dict of metric names → values (must be JSON-serializable).
        outpath: File path to save the JSON report.

    Returns:
        Path to the saved JSON file.
    """
    out = Path(outpath)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Convert numpy scalars to Python types for JSON serialization
    def _to_serializable(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    serializable = {k: _to_serializable(v) for k, v in metrics.items()}

    with open(out, "w") as f:
        json.dump(serializable, f, indent=2)

    logger.info("Metrics report saved to %s", out.resolve())
    return out


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    print("=== Evaluation Demo (synthetic data) ===\n")
    rng = np.random.default_rng(0)
    n_docs = 5
    custom_embs = rng.standard_normal((n_docs, 100)).astype(np.float32)
    baseline_embs = rng.standard_normal((n_docs, 384)).astype(np.float32)
    labels = np.array([0, 0, 1, 1, 2])
    doc_names = [f"doc_{i}.pdf" for i in range(n_docs)]

    compare_embeddings_matrix(custom_embs, baseline_embs, doc_names, n_neighbors=2)

    p1 = plot_clusters_2d(custom_embs, labels, doc_names, title="Custom (demo)")
    p2 = plot_clusters_2d(
        baseline_embs, labels, doc_names,
        title="Baseline (demo)", outpath="outputs/clusters_baseline_demo.png"
    )
    p3 = plot_similarity_heatmap(custom_embs, doc_names, title="Custom Sim (demo)")
    print(f"Plots saved: {p1}, {p2}, {p3}")

    metrics = {"custom_silhouette": 0.42, "baseline_silhouette": 0.31, "n_docs": n_docs}
    save_metrics_report(metrics)
    print("Done.")
