# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is an AI Engineer assignment to build a **domain-specific embedder** for legal documents. The task involves:

1. Preprocessing 5 legal PDFs in `data/`
2. Training a custom (domain-specific) embedding model
3. Generating embeddings and performing clustering (traditional methods)
4. Comparing the custom embedder against a baseline embedding model using similarity checks and clustering separation metrics (e.g., silhouette score)
5. Producing 3–5 metrics or visualizations (plots, cluster maps, neighbor checks)
6. A short summary of findings, challenges, and model behavior
7. A `main.py` (or equivalent) that demonstrates required function calls

No frontend is required. Embedding length need not be long — the approach is what matters.

## Environment

- Python 3.11 via `embedded_venv/` (activate with `source embedded_venv/bin/activate`)
- The venv currently has only `setuptools`; install dependencies as needed into it

```bash
source embedded_venv/bin/activate
pip install <package>
```

## Data

`data/` contains 5 legal PDFs (U.S. court documents/briefs). These are the domain corpus for training and evaluation.

## Suggested Architecture

- `preprocessing.py` — PDF text extraction, cleaning, tokenization
- `embedder.py` — Custom domain embedder (e.g., fine-tuned or trained from scratch: Word2Vec/FastText on domain corpus, or fine-tuned sentence-transformer)
- `baseline.py` — Baseline embedding model (e.g., a pre-trained `sentence-transformers` model used as-is)
- `clustering.py` — Clustering logic (K-Means, DBSCAN, etc.) and separation metrics
- `evaluation.py` — Similarity checks, silhouette scores, and visualizations
- `main.py` — Entry point that calls all the above in sequence

A Jupyter notebook (`notebook.ipynb`) is an acceptable alternative to separate `.py` files.

## Running

```bash
source embedded_venv/bin/activate
python main.py
```
