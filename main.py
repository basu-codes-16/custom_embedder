"""
main.py
-------
End-to-end pipeline for the Custom Embedder assignment.

Steps
-----
1. Extract and preprocess text from all PDFs in --data_dir.
2. Train a domain-specific Word2Vec model on the corpus (or load cached).
3. Compute one embedding per document (custom + baseline).
4. Run K-Means clustering on both embedding sets.
5. Evaluate: silhouette scores, nearest-neighbor comparison, plots, metrics JSON.

Usage
-----
    # First run (train + embed + cluster):
    python main.py

    # Re-train the Word2Vec model from scratch:
    python main.py --retrain

    # Custom settings:
    python main.py --n_clusters 3 --data_dir data/ --output_dir outputs/

One-time NLTK setup (run once):
    python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import numpy as np

# Project modules
import preprocessing
import embedder as embedder_module
import baseline as baseline_module
import clustering as clustering_module
import evaluation

logger = logging.getLogger(__name__)

_DEFAULT_MODEL_PATH = "models/word2vec.bin"
_DEFAULT_N_CLUSTERS = 3
_DEFAULT_DATA_DIR = "data/"
_DEFAULT_OUTPUT_DIR = "outputs/"


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Custom Embedder pipeline — trains Word2Vec on legal PDFs "
                    "and compares against a sentence-transformer baseline."
    )
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Force re-training of the Word2Vec model even if a saved model exists.",
    )
    parser.add_argument(
        "--n_clusters",
        type=int,
        default=_DEFAULT_N_CLUSTERS,
        help=f"Number of K-Means clusters (default: {_DEFAULT_N_CLUSTERS}).",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=_DEFAULT_DATA_DIR,
        help=f"Path to directory containing PDF files (default: '{_DEFAULT_DATA_DIR}').",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=_DEFAULT_OUTPUT_DIR,
        help=f"Directory for plots, CSVs, and metrics JSON (default: '{_DEFAULT_OUTPUT_DIR}').",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=_DEFAULT_MODEL_PATH,
        help=f"Path for saving/loading the Word2Vec model (default: '{_DEFAULT_MODEL_PATH}').",
    )
    parser.add_argument(
        "--log_level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO).",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Pipeline steps
# ---------------------------------------------------------------------------


def step_preprocess(data_dir: str) -> tuple[list[str], dict[str, list[str]]]:
    """
    Step 1: Load and preprocess PDFs.

    Returns:
        token_sentences: Flat list of token lists (for Word2Vec training).
        doc_sentences:   Mapping of {filename: [sentence, ...]} (for embedding).
    """
    print("\n[1/5] Preprocessing PDFs …")
    token_sentences = preprocessing.load_word_tokens(data_dir)
    doc_sentences = preprocessing.load_document_sentences(data_dir)
    print(
        f"      {len(doc_sentences)} documents, "
        f"{sum(len(v) for v in doc_sentences.values())} sentences, "
        f"{sum(len(t) for t in token_sentences):,} tokens."
    )
    return token_sentences, doc_sentences


def step_train_custom(
    token_sentences: list[list[str]],
    model_path: str,
    retrain: bool,
):
    """
    Step 2: Train (or load) the custom Word2Vec embedder.

    Returns:
        Trained gensim Word2Vec model.
    """
    print("\n[2/5] Custom embedder (Word2Vec) …")
    model_exists = Path(model_path).exists()

    if model_exists and not retrain:
        print(f"      Found saved model at '{model_path}'. Loading (use --retrain to override).")
        w2v = embedder_module.load_word2vec(model_path)
    else:
        if retrain and model_exists:
            print("      --retrain flag set. Re-training from scratch.")
        else:
            print("      No saved model found. Training …")
        w2v = embedder_module.train_word2vec(token_sentences, output_path=model_path)
    print(f"      Vocabulary size: {len(w2v.wv):,} | Embedding dim: {w2v.wv.vector_size}")
    return w2v


def step_embed(
    doc_sentences: dict[str, list[str]],
    w2v,
    output_dir: str,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """
    Step 3: Compute document-level embeddings for both custom and baseline models.

    Returns:
        doc_names:           Sorted list of document filenames.
        custom_embeddings:   Array of shape (n_docs, custom_dim).
        baseline_embeddings: Array of shape (n_docs, baseline_dim).
    """
    print("\n[3/5] Generating embeddings …")

    # Custom embeddings
    custom_doc_embs = embedder_module.get_document_embeddings(doc_sentences, w2v)

    # Baseline embeddings (lazy-loads the sentence-transformer)
    baseline_doc_embs = baseline_module.get_document_embeddings(doc_sentences)

    # Align by sorted document name for consistent ordering
    doc_names = sorted(doc_sentences.keys())
    custom_matrix = np.stack([custom_doc_embs[n] for n in doc_names])
    baseline_matrix = np.stack([baseline_doc_embs[n] for n in doc_names])

    print(f"      Custom   embeddings: {custom_matrix.shape}")
    print(f"      Baseline embeddings: {baseline_matrix.shape}")
    return doc_names, custom_matrix, baseline_matrix


def step_cluster(
    doc_names: list[str],
    custom_matrix: np.ndarray,
    baseline_matrix: np.ndarray,
    n_clusters: int,
    output_dir: str,
) -> tuple[dict, dict]:
    """
    Step 4: Cluster both embedding sets and compute silhouette scores.

    Returns:
        custom_result, baseline_result — dicts from clustering.cluster_and_score()
    """
    print(f"\n[4/5] Clustering (k={n_clusters}) …")

    custom_result = clustering_module.cluster_and_score(
        custom_matrix, doc_names,
        n_clusters=n_clusters, tag="custom", output_dir=output_dir,
    )
    baseline_result = clustering_module.cluster_and_score(
        baseline_matrix, doc_names,
        n_clusters=n_clusters, tag="baseline", output_dir=output_dir,
    )

    print(f"      Custom   silhouette: {custom_result['silhouette']:.4f}")
    print(f"      Baseline silhouette: {baseline_result['silhouette']:.4f}")
    print(f"      Custom   labels:     {custom_result['labels'].tolist()}")
    print(f"      Baseline labels:     {baseline_result['labels'].tolist()}")
    return custom_result, baseline_result


def step_evaluate(
    doc_names: list[str],
    custom_matrix: np.ndarray,
    baseline_matrix: np.ndarray,
    custom_result: dict,
    baseline_result: dict,
    output_dir: str,
) -> None:
    """
    Step 5: Print nearest-neighbor comparisons, save plots, and write metrics JSON.
    """
    print(f"\n[5/5] Evaluation & visualisation → {output_dir}")

    # Nearest-neighbor comparison (printed to stdout)
    evaluation.compare_embeddings_matrix(
        custom_matrix, baseline_matrix, doc_names, n_neighbors=min(3, len(doc_names) - 1)
    )

    # 2-D cluster scatter plots
    evaluation.plot_clusters_2d(
        custom_matrix, custom_result["labels"], doc_names,
        title="Custom Word2Vec Clusters (PCA)",
        outpath=os.path.join(output_dir, "clusters_custom.png"),
    )
    evaluation.plot_clusters_2d(
        baseline_matrix, baseline_result["labels"], doc_names,
        title="Baseline (MiniLM) Clusters (PCA)",
        outpath=os.path.join(output_dir, "clusters_baseline.png"),
    )

    # Cosine similarity heatmaps
    evaluation.plot_similarity_heatmap(
        custom_matrix, doc_names,
        title="Custom Word2Vec — Cosine Similarity",
        outpath=os.path.join(output_dir, "similarity_custom.png"),
    )
    evaluation.plot_similarity_heatmap(
        baseline_matrix, doc_names,
        title="Baseline (MiniLM) — Cosine Similarity",
        outpath=os.path.join(output_dir, "similarity_baseline.png"),
    )

    # Metrics JSON
    metrics = {
        "custom_silhouette": custom_result["silhouette"],
        "baseline_silhouette": baseline_result["silhouette"],
        "n_documents": len(doc_names),
        "n_clusters": int(np.max(custom_result["labels"])) + 1,
        "custom_embedding_dim": int(custom_matrix.shape[1]),
        "baseline_embedding_dim": int(baseline_matrix.shape[1]),
        "documents": doc_names,
        "custom_cluster_labels": custom_result["labels"].tolist(),
        "baseline_cluster_labels": baseline_result["labels"].tolist(),
    }
    evaluation.save_metrics_report(metrics, outpath=os.path.join(output_dir, "metrics.json"))

    print("\n  Output files:")
    for fname in [
        "clusters_custom.png", "clusters_baseline.png",
        "similarity_custom.png", "similarity_baseline.png",
        "metrics.json",
        "cluster_labels_custom.csv", "cluster_labels_baseline.csv",
    ]:
        fpath = Path(output_dir) / fname
        status = "✓" if fpath.exists() else "✗"
        print(f"    [{status}] {fpath}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(levelname)s: %(message)s",
    )

    print("=" * 60)
    print("  Custom Embedder Pipeline")
    print("=" * 60)
    print(f"  Data dir:    {args.data_dir}")
    print(f"  Output dir:  {args.output_dir}")
    print(f"  Model path:  {args.model_path}")
    print(f"  n_clusters:  {args.n_clusters}")
    print(f"  Retrain:     {args.retrain}")

    # Ensure output directories exist
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    Path(args.model_path).parent.mkdir(parents=True, exist_ok=True)

    # Run pipeline
    token_sentences, doc_sentences = step_preprocess(args.data_dir)
    w2v = step_train_custom(token_sentences, args.model_path, args.retrain)
    doc_names, custom_matrix, baseline_matrix = step_embed(
        doc_sentences, w2v, args.output_dir
    )
    custom_result, baseline_result = step_cluster(
        doc_names, custom_matrix, baseline_matrix, args.n_clusters, args.output_dir
    )
    step_evaluate(
        doc_names, custom_matrix, baseline_matrix,
        custom_result, baseline_result, args.output_dir,
    )

    print("\n" + "=" * 60)
    print("  Pipeline complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
