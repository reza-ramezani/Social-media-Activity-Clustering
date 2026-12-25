<div align="center">

# Clustering Reddit Users from Embeddings

**Standardisation · PCA · k-means · Elbow method · Silhouette analysis**
on 118,381 Reddit user embeddings (SNAP)

[![Python](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-PCA%20%7C%20KMeans-F7931E.svg)](https://scikit-learn.org/)
[![Dataset: SNAP](https://img.shields.io/badge/data-SNAP%20Reddit%20embeddings-informational.svg)](https://snap.stanford.edu/data/web-redditEmbeddings.html)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/reza-ramezani/Social-media-Activity-Clustering/blob/main/Reddit%20Users%20Clustering.ipynb)

[Overview](#overview) · [Dataset](#dataset) · [Method](#method) · [Results](#results) · [Interpretation](#interpretation) · [Limitations](#limitations-and-known-issues) · [Reproduce](#reproducibility) · [Cite](#citation)

</div>

---

## Overview

Social platforms are made of communities whose members behave and talk alike. This project groups **Reddit users** by the similarity of their pre-computed **300-dimensional embeddings** to find candidate communities. It implements a compact, fully reproducible pipeline:

1. standardise the embeddings,
2. reduce them to two principal components with **PCA** (efficient computation and direct visualisation),
3. choose the number of clusters *K* with the **elbow method** (inertia) and **silhouette analysis**,
4. fit **k-means** with the selected *K*.

| | |
|---|---|
| **Task** | Unsupervised user clustering (community detection on user embeddings) |
| **Data** | 118,381 users × 300 embedding dimensions |
| **Preprocessing** | `StandardScaler` → `PCA(n_components=2)` |
| **Clustering** | `KMeans`, *K* chosen from inertia (K = 1…20) and silhouette score (K = 3…9) |
| **Selected K** | **3** (final model: `KMeans(n_clusters=3, random_state=0)`) |

```mermaid
flowchart LR
    A[(SNAP<br/>web-redditEmbeddings-users.csv<br/>118,381 x 301)] --> B[Drop user-id column<br/>118,381 x 300]
    B --> C[StandardScaler<br/>zero mean, unit variance]
    C --> D[PCA<br/>300 → 2 dimensions]
    D --> E[Elbow method<br/>K = 1..20, inertia]
    D --> F[Silhouette analysis<br/>K = 3..9]
    E --> G{Choose K}
    F --> G
    G --> H[k-means<br/>K = 3, random_state = 0]
    H --> I[User communities]
```

---

## Dataset

| Property | Value |
|---|---|
| Name | Reddit user embeddings (`web-redditEmbeddings-users.csv`) |
| Source | [Stanford SNAP](https://snap.stanford.edu/data/web-redditEmbeddings.html), loaded directly from `https://snap.stanford.edu/data/web-redditEmbeddings-users.csv` |
| Users | 118,381 |
| Features | 300 embedding dimensions (first column = user identifier, dropped before modelling) |
| Header | none (`header=None`) |
| Original reference | Kumar, S., Zhang, X., & Leskovec, J. (2019). *Predicting dynamic embedding trajectory in temporal interaction networks.* ACM SIGKDD. |

<details>
<summary><b>Click to expand: first rows of the embedding matrix (dimensions 1–10 and 291–300)</b></summary>

| user row | 1 | 2 | 3 | 4 | 5 | … | 296 | 297 | 298 | 299 | 300 |
|---:|---:|---:|---:|---:|---:|:-:|---:|---:|---:|---:|---:|
| 0 | −0.2243 | 0.0343 | −0.0827 | 0.0047 | 0.0070 | … | 0.5344 | 0.2188 | 0.2692 | −0.4126 | −0.4691 |
| 1 | −0.3068 | 0.2593 | −0.9503 | 0.5600 | −0.3650 | … | −0.4557 | 0.4166 | −0.2198 | −0.5689 | −0.4778 |
| 2 | −0.2346 | 0.6092 | −0.0654 | −0.2123 | 0.2698 | … | 0.3442 | 0.1400 | 0.5792 | −0.0465 | −0.7055 |
| 3 | 0.2530 | 0.5481 | −0.5387 | 0.3752 | −0.1291 | … | 0.3562 | 0.0958 | 0.4030 | −0.3208 | −0.7354 |
| 4 | −0.0081 | 0.0506 | −0.2951 | −0.0465 | 0.0424 | … | −0.1708 | 0.2845 | −0.1448 | −0.0500 | −0.3416 |

</details>

---

## Method

### 1 · Standardisation
PCA is sensitive to the scale of the input variables; features with larger variance would dominate the components. All 300 dimensions are therefore standardised with `StandardScaler` (output shape `(118381, 300)`).

### 2 · Dimensionality reduction (PCA)
The standardised matrix is projected onto **two principal components** (`(118381, 300)` → `(118381, 2)`). The two-dimensional space keeps the silhouette computation, which scales quadratically with the number of points, tractable and allows direct plotting.

### 3 · Choosing the number of clusters

| Criterion | What it measures | Range tested | Settings |
|---|---|---|---|
| **Elbow method** | within-cluster sum of squares (inertia) | K = 1 … 20 | `KMeans(n_clusters=k, random_state=42)` |
| **Silhouette score** | cohesion vs. separation of clusters (−1 … 1; higher is better) | K = 3 … 9 | `KMeans(init="k-means++", n_init=8)`, `silhouette_score` on all 118,381 points |

### 4 · Final model
`KMeans(n_clusters=3, random_state=0)` fitted on the two-dimensional PCA embedding.

---

## Results

### Elbow method (inertia)

<p align="center"><img src="docs/figures/elbow_method.png" alt="Inertia against number of clusters for K from 1 to 20, with a dashed line at K = 3" width="62%"></p>

Inertia drops steeply up to K = 3 (from about 1.5 × 10⁶ at K = 1 to about 6.8 × 10⁵ at K = 3) and decreases only gradually afterwards, reaching about 1.3 × 10⁵ at K = 20. The visible bend ("elbow") is at **K = 3**, marked by the dashed line. (Values read from the figure.)

### Silhouette analysis

<p align="center"><img src="docs/figures/silhouette_analysis_original.png" alt="Silhouette score curve" width="52%"><br><em>Figure: original notebook output (see the note on the x-axis labels below).</em></p>

> **Reading the figure correctly.** In the notebook, silhouette scores were computed for **K = 3 … 9** but plotted against `range(2, 9)`, so each x-axis label is one lower than the K it represents. Re-labelled, the scores read from the curve are approximately:

| K | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|
| Silhouette (≈, read from the plot) | 0.326 | 0.328 | 0.322 | **0.334** | 0.320 | 0.327 | 0.321 |

The whole curve lies between about **0.320 and 0.334**: the silhouette score is nearly flat across K, i.e. it does not strongly favour any particular number of clusters. K = 3 scores about 0.326, within roughly 0.008 of the maximum (K = 6).

```mermaid
xychart-beta
    title "Silhouette score vs. K (approximate values read from the plot)"
    x-axis [3, 4, 5, 6, 7, 8, 9]
    y-axis "Silhouette" 0.318 --> 0.336
    line [0.326, 0.328, 0.322, 0.334, 0.320, 0.327, 0.321]
```

### Summary

| Quantity | Value |
|---|---|
| Users clustered | 118,381 |
| Input dimensionality → after PCA | 300 → 2 |
| Selected number of clusters | **K = 3** |
| Elbow location | K = 3 |
| Silhouette range over K = 3…9 | ≈ 0.320 – 0.334 (maximum at K = 6) |
| Silhouette at K = 3 | ≈ 0.326 |

---

## Interpretation

* **Structure.** Within the two-dimensional PCA space the user embeddings are best summarised by a **small number of broad groups**: the inertia curve shows clear diminishing returns beyond K = 3.
* **Weak separation.** Silhouette values of about 0.32–0.33 indicate clusters that are moderately cohesive but overlap, and the near-flat curve means that finer partitions (up to K = 9) are almost equally supported by this metric. The choice of K = 3 is therefore a parsimony decision driven mainly by the elbow criterion rather than a sharp optimum.
* **Potential applications** (from the project's analysis): recommending subreddits or content by community membership, targeting content to user groups, studying community structure and dynamics, and flagging users who deviate from their cluster.

---

## Limitations and known issues

1. **Silhouette x-axis offset.** As explained above, the silhouette curve is shifted by one on the x-axis in the original notebook output; the corrected reading shows a flat curve peaking at K = 6 rather than supporting K = 3 specifically.
2. **Information loss from 2-D PCA.** The 300 → 2 projection discards most of the variance; the explained-variance ratio is not reported, and clustering is performed in the reduced space only.
3. **Reproducibility.** The silhouette loop uses `n_init=8` without a fixed `random_state`, so its values vary slightly between runs. The elbow loop (`random_state=42`) and the final model (`random_state=0`) are seeded.
4. **Final clusters not yet characterised.** The notebook fits the K = 3 model but does not yet report cluster sizes, a silhouette / Davies–Bouldin value for the final partition, a scatter plot of the clusters, or a profile of what distinguishes them (e.g. subreddit activity). Interpretation in terms of "interests" or "communities" is therefore a hypothesis, not a result.
5. **Algorithm choice.** k-means assumes roughly spherical, similarly sized clusters; density-based or model-based alternatives are untested.

## Planned improvements

- [ ] Fix the silhouette axis (`range(3, 10)`), seed every run and report the explained variance of the PCA
- [ ] Cluster-size table, final silhouette, Davies–Bouldin and Calinski–Harabasz scores
- [ ] 2-D scatter of the K = 3 clusters with centroids
- [ ] Compare against clustering in the full 300-D (or ≥ 50-D PCA) space, MiniBatchKMeans, Gaussian mixtures, HDBSCAN
- [ ] Stability analysis across seeds (adjusted Rand index) and cluster profiling
- [ ] Refactor the notebook into a tested Python package with a CLI

---

## Reproducibility

```bash
git clone https://github.com/reza-ramezani/Social-media-Activity-Clustering.git
cd Social-media-Activity-Clustering
pip install pandas numpy scikit-learn matplotlib seaborn
jupyter notebook "Reddit Users Clustering.ipynb"
```

Or open the notebook in **Google Colab** with the badge above. The data are streamed from the SNAP website at run time (an internet connection is required). Computing the silhouette score on all 118,381 points is the most expensive step.

### Repository layout

```
.
├── Reddit Users Clustering.ipynb   # full analysis with outputs
├── docs/figures/                   # figures used in this README
├── CITATION.cff
├── LICENSE
└── README.md
```

---

## Citation

```bibtex
@software{ramezani_reddit_user_clustering,
  author  = {Ramezani, Mohammadreza},
  title   = {Social media activity clustering: Reddit users},
  year    = {2026},
  url     = {https://github.com/reza-ramezani/Social-media-Activity-Clustering}
}
```

GitHub also renders a ready-made citation from [`CITATION.cff`](CITATION.cff).

**Dataset reference.** Kumar, S., Zhang, X., & Leskovec, J. (2019). Predicting dynamic embedding trajectory in temporal interaction networks. *Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining.*

## License

Released under the [MIT License](LICENSE). Dataset terms are given on the [SNAP page](https://snap.stanford.edu/data/web-redditEmbeddings.html).
