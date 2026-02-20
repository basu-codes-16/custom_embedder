# Custom Domain Embedder — Legal Documents

A domain-specific text embedder trained on a corpus of U.S. legal documents (court briefs and opinions). Compares a custom Word2Vec model trained on the domain corpus against a pre-trained sentence-transformer baseline (`all-MiniLM-L6-v2`) using clustering and similarity metrics.

Please check SUMMARY.md for a summary of the findings with detailed insights — Q2**.

---

## Project Structure

```
custom_embedder/
├── data/                   # Input PDFs (5 U.S. legal documents)
├── models/                 # Saved Word2Vec model (generated)
├── outputs/                # Plots, CSVs, metrics JSON (generated)
├── preprocessing.py        # PDF extraction, cleaning, tokenization
├── embedder.py             # Custom Word2Vec embedder (train + embed)
├── baseline.py             # Sentence-transformer baseline
├── clustering.py           # K-Means clustering + silhouette score
├── evaluation.py           # Nearest-neighbor comparison, plots, metrics
├── main.py                 # End-to-end pipeline entry point
└── requirements.txt
```

---

## Setup

**1. Create and activate the virtual environment**

```bash
python3.11 -m venv embedded_venv
source embedded_venv/bin/activate
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

**3. Download NLTK tokenizer data (one-time)**

```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
```

---

## Running the Pipeline

**Standard run** (trains Word2Vec if no saved model exists):

```bash
python main.py
```

**Full run with explicit flags:**

```bash
python main.py --retrain --n_clusters 3 --data_dir data --output_dir outputs
```

| Flag | Default | Description |
|------|---------|-------------|
| `--retrain` | off | Force re-training of Word2Vec even if a saved model exists |
| `--n_clusters` | `3` | Number of K-Means clusters |
| `--data_dir` | `data/` | Directory containing input PDF files |
| `--output_dir` | `outputs/` | Directory for all generated output files |
| `--model_path` | `models/word2vec.bin` | Where to save/load the Word2Vec model |
| `--log_level` | `INFO` | Logging verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |

---

## Docker

```bash
docker build -t custom-embedder .
docker run --rm \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/outputs:/app/outputs \
  custom-embedder --retrain --n_clusters 3
```

---

## Outputs

After a successful run, `outputs/` contains:

| File | Description |
|------|-------------|
| `clusters_custom.png` | 2-D PCA scatter plot of Word2Vec document clusters |
| `clusters_baseline.png` | 2-D PCA scatter plot of baseline (MiniLM) clusters |
| `similarity_custom.png` | Cosine similarity heatmap — custom embedder |
| `similarity_baseline.png` | Cosine similarity heatmap — baseline embedder |
| `cluster_labels_custom.csv` | Per-document cluster assignments (custom) |
| `cluster_labels_baseline.csv` | Per-document cluster assignments (baseline) |
| `metrics.json` | Silhouette scores, embedding dims, cluster labels |

The pipeline also prints nearest-neighbor comparisons to stdout for both models.
