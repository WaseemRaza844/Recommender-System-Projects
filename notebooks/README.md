# Recommender Systems Portfolio (10 Projects)

**Author:** Waseem Raza  
**Date:** August 09, 2025

This repository showcases a structured, end-to-end portfolio of **10 recommender system projects**, progressing from fundamentals to advanced methods. Each project lives in its own Jupyter notebook with:
- Clear motivation and problem statement
- Online data pull on first run, with caching under `./data`
- Rigorous EDA with publication-quality **300 dpi** plots
- Multiple baselines vs. target models
- Evaluation with ranking metrics (Recall@K, Precision@K, MAP@K, NDCG@K, Coverage)
- Post-training **sensitivity analysis**
- Conclusions and next steps

## Repository Structure
```
recsys-portfolio-waseem-raza/
├── code/
│   └── common/
│       └── utils.py            # download + plotting helpers (shared)
├── data/                       # auto-populated; cached between runs
├── models/
│   ├── p01/ ... p10/           # saved artifacts per project
├── results/
│   ├── p01/ ... p10/           # figures/tables per project
├── p01_popularity_and_baselines.ipynb
├── p02_user_item_knn.ipynb
├── p03_matrix_factorization_explicit.ipynb
├── p04_implicit_feedback_bpr.ipynb
├── p05_content_based_nlp.ipynb
├── p06_hybrid_stacking.ipynb
├── p07_sequence_aware_gru4rec.ipynb
├── p08_context_aware_fm_deepfm.ipynb
├── p09_knowledge_graph_recs.ipynb
├── p10_bandits_and_causality.ipynb
└── README.md
```

## Datasets
Projects default to widely used public datasets (MovieLens, Goodbooks-10k, LastFM). On first run, the notebook fetches the dataset and places it in `./data` with a **project-prefixed** filename. Subsequent runs reuse the cached files to avoid repeated downloads.

## How to Use
1. **Clone** this repo and open in VS Code or Jupyter.
2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   pip install -U pip wheel
   pip install numpy pandas scipy scikit-learn implicit lightfm polars matplotlib joblib
   ```
3. Run any notebook in order (p01 → p10). Artifacts and figures are saved under `./models/<pid>` and `./results/<pid>`.

## Project Roadmap (Brief)
1. **p01** – Popularity & bias baselines, metric sanity checks  
2. **p02** – User-/Item-kNN CF, similarity choices, shrinkage  
3. **p03** – Explicit MF (ALS/SGD), regularization sweeps  
4. **p04** – Implicit feedback with BPR/WARP, sampling strategies  
5. **p05** – Content-based NLP + hybrid score blending  
6. **p06** – Stacked hybrid with a meta-ranker (Logistic/GBDT)  
7. **p07** – Sequence-aware (GRU4Rec) vs session-kNN  
8. **p08** – Context-aware FM/DeepFM with temporal contexts  
9. **p09** – Lightweight knowledge-graph enhanced recommendations  
10. **p10** – Contextual bandits & offline policy evaluation (IPS/DR)

---

> This portfolio emphasizes **explainability, robustness, and practical trade-offs** throughout, highlighting where each approach shines or fails in real-world settings.
