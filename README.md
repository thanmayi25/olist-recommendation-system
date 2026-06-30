# Olist Product Recommendation System

A hybrid product recommendation engine built on real Brazilian e-commerce data. 
This was one of those projects where the data itself told me what approach to take 
— turns out 96.9% of customers only buy once, which completely changes how you 
think about recommendations.

## Live Demo
- App: https://olist-recommendation-system-fzwzqsp2eddupobcp4nntt.streamlit.app
- API: https://olist-recommendation-system.onrender.com/docs

## What I Built

A three-tier hybrid recommender that adapts based on how much it knows about a user:
- **Multi-purchase users** → ALS collaborative filtering (finds hidden patterns)
- **Single-purchase users** → content-based filtering (similar category, price, and rating)
- **New users** → popularity fallback (most bought products)

This tiered approach came directly from understanding the data, not just 
applying a standard algorithm.

## The Business Problem

Olist had 98,666 orders and an average order value of R$137.75, but only 12.44% 
of customers ever came back for a second purchase. If a recommendation system 
could move that number by just 2%, that's roughly R$271,000 in additional revenue.
That's the actual business case behind the ML work.

## Model Features

Each product is represented using three signals:
- **Category** (one-hot encoded)
- **Price** (min-max normalized)
- **Average review rating** (derived from customer reviews, min-max normalized)

Adding review ratings means content-based recommendations now account for product 
quality, not just category and price similarity. ALS recommendations are 
additionally re-ranked by rating after retrieval, so among equally relevant 
candidates, the higher-rated product surfaces first.

## Key Technical Decisions (and why)

**Why implicit library instead of Surprise?**
Most recommendation tutorials use Surprise for collaborative filtering, but that's 
built for explicit ratings (like Netflix stars). Purchase data is implicit feedback 
— you don't know if someone loved a product, just that they bought it. ALS handles 
this correctly.

**Why time-based train/test split?**
Random splits leak future data into training, which makes metrics look better than 
they actually are. I split by time — train on past purchases, evaluate on future 
ones. More realistic, more honest.

**Why category-level evaluation?**
With 32,951 unique products and most users buying only once, exact product-level 
metrics will always look low. Category-level precision showed ALS actually learning 
meaningful patterns, not just guessing.

**Why NDCG alongside Precision/Recall?**
Precision and Recall treat every position in the top-5 equally — a hit at position 1 
counts the same as a hit at position 5. NDCG discounts hits by rank, which better 
reflects real usage, since users click the first recommendation far more than the last.

## Stack
- Python, pandas, numpy, scipy
- implicit (ALS matrix factorization)
- scikit-learn (content-based similarity)
- FastAPI (REST API)
- Streamlit (frontend)
- Render + Streamlit Cloud (deployment)
- Git LFS (large model files)

## Results

| Model | Precision@5 | Recall@5 | NDCG@5 |
|---|---|---|---|
| Popularity Baseline | 0.0010 | 0.0050 | 0.0050 |
| ALS Collaborative Filtering | 0.0010 | 0.0050 | 0.0022 |

Numbers look low — that's expected and honest given the data sparsity. The 
evaluation set only contains users who appear in both train and test periods, 
and since 96.9% of customers buy exactly once, that overlapping group is tiny 
and skewed toward unusual repeat buyers (some appear to be resellers). With so 
few evaluated users, NDCG is sensitive to individual hits, which is why ALS 
doesn't outperform the popularity baseline on this metric despite learning real 
patterns. The more informative signal is category-level relevance and the 
business impact estimation, not raw hit rate on a dataset this sparse.

## Project Structure
├── app.py                               # FastAPI backend (4 endpoints)
├── streamlit_app.py                     # Streamlit frontend
├── olist_recommendation_notebook.ipynb  # Full analysis
├── saved_models/                        # Trained models (Git LFS)
└── requirements.txt

## What I'd Do With More Time
- Session-based recommendations (better for one-time buyers)
- Add product image embeddings for visual similarity
## Dataset
Brazilian E-Commerce Public Dataset by Olist — 
https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
