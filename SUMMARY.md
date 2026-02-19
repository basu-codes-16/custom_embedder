# Summary — Custom Domain Embedder

## Approach

A Word2Vec model (via `gensim`) was trained from scratch on the tokenized text of five U.S. legal documents (court briefs and opinions). The training corpus was derived entirely from the provided PDFs — no external text was used — making the vocabulary and word co-occurrence statistics domain-specific to legal language.

**Key training parameters:**
- `vector_size = 100` (embedding dimensionality)
- `window = 5` (context window)
- `min_count = 1` (all tokens included, given the small corpus)
- `epochs = 50`

Document-level embeddings were produced by **mean-pooling the word vectors** of all tokens in a document's sentences. Out-of-vocabulary tokens are skipped; if all tokens are OOV, a zero vector is returned.

---

## Baseline

The baseline is **`all-MiniLM-L6-v2`** from the `sentence-transformers` library — a general-purpose bi-encoder producing 384-dimensional embeddings, pre-trained on hundreds of millions of sentence pairs. It is used as-is with no fine-tuning, serving as a strong off-the-shelf reference point.

Document embeddings from the baseline are also produced by mean-pooling sentence-level embeddings.

---

## Results

Both models were run against the same 5 documents with K-Means (k=3). Results are from `outputs/metrics.json`.

### Silhouette Scores

| Model | Embedding Dim | Silhouette Score |
|-------|--------------|-----------------|
| Custom Word2Vec | 100 | **0.1391** |
| Baseline (MiniLM) | 384 | 0.1302 |

The custom embedder achieves a marginally higher silhouette score, suggesting that domain-tuned word co-occurrence statistics produce slightly tighter within-cluster cohesion on this specific corpus.

> Note: Both scores are low (range −1 to 1), which is expected given only 5 documents and 3 clusters — there is minimal statistical power to separate clusters meaningfully at this scale.

### Cluster Assignments

Both models produced **identical cluster assignments**:

| Document | Custom Cluster | Baseline Cluster |
|----------|---------------|-----------------|
| `20240809133545974_23-980_petbrief.pdf` | 2 | 2 |
| `22-1165_10n2.pdf` | 0 | 0 |
| `23-980bsacus_facebookvamalgamatedbank.pdf` | 2 | 2 |
| `USCOURTS-ilnd-1_04-cv-00397-5.pdf` | 0 | 0 |
| `comp26286.pdf` | 1 | 1 |

The agreement suggests the two petition briefs (`23-980_petbrief` and `23-980bsacus`) are semantically similar under both models, and `22-1165` and `USCOURTS-ilnd` share another cluster — plausibly due to overlapping legal arguments or case types.

### Visualizations

Cluster scatter plots (2-D PCA projection) and cosine similarity heatmaps are saved in `outputs/`:

- `outputs/clusters_custom.png` — Word2Vec cluster map
- `outputs/clusters_baseline.png` — MiniLM cluster map
- `outputs/similarity_custom.png` — Cosine similarity heatmap (custom)
- `outputs/similarity_baseline.png` — Cosine similarity heatmap (baseline)

---

## Challenges

**1. Very small corpus (5 documents)**
Word2Vec is a count-based model that benefits from large corpora. With only 5 PDFs, the vocabulary is limited and co-occurrence statistics are sparse, reducing the quality of word vectors. `min_count=1` was used to avoid discarding rare legal terms, but this also means low-frequency vectors are noisy.

**2. Aggregation strategy (mean-pooling)**
Mean-pooling word vectors into a document embedding discards word order, sentence structure, and long-range semantic dependencies. Legal documents contain highly structured argumentation where these relationships matter. A hierarchical approach (sentence → paragraph → document) would be more faithful.

**3. Evaluation at k=3 with 5 samples**
With 5 documents and 3 clusters, the silhouette score's interpretability is severely limited — having only 1–2 documents per cluster makes within-cluster variance nearly meaningless statistically.

**4. PDF extraction noise**
`pdfminer.six` occasionally produces garbled text from scanned or image-based PDFs. Heuristic header/footer stripping (page numbers, short lines) is applied but is imperfect for complex legal formatting.

---

## Potential Improvements

- **Larger corpus**: Add more legal documents (e.g., from CourtListener or CAP) to make Word2Vec vectors more reliable.
- **Fine-tuned sentence-transformer**: Use `MultipleNegativesRankingLoss` with synthetic sentence pairs (e.g., sentences from the same document as positives) to adapt MiniLM to legal language.
- **Hierarchical embedding**: Embed at sentence level, aggregate to paragraph, then document — rather than flat mean-pooling.
- **TF-IDF weighted pooling**: Weight word vectors by their TF-IDF scores within each document to down-weight common legal boilerplate ("the court", "plaintiff", etc.).
- **Better clustering evaluation**: Use Davies-Bouldin index or within-cluster sum-of-squares in addition to silhouette score; try DBSCAN to let the cluster count emerge from the data.
- **UMAP visualization**: Replace PCA for 2-D projection — UMAP better preserves local neighborhood structure in high-dimensional embedding spaces.

---

## Resources Referenced

- Mikolov et al. (2013) — *Efficient Estimation of Word Representations in Vector Space* (Word2Vec original paper)
- Reimers & Gurevych (2019) — *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks* (sentence-transformers)
- `gensim` documentation: https://radimrehurek.com/gensim/models/word2vec.html
- `sentence-transformers` documentation: https://www.sbert.net
- `pdfminer.six` documentation: https://pdfminersix.readthedocs.io
- scikit-learn silhouette score: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html
