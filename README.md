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
- **Single-purchase users** → content-based filtering (similar category + price)
- **New users** → popularity fallback (most bought products)

This tiered approach came directly from understanding the data, not just 
applying a standard algorithm.

## The Business Problem
Olist had 98,666 orders and an average order value of R$137.75, but only 12.44% 
of customers ever came back for a second purchase. If a recommendation system 
could move that number by just 2%, that's roughly R$271,000 in additional revenue.
That's the actual business case behind the ML work.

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

## Stack
- Python, pandas, numpy, scipy
- implicit (ALS matrix factorization)
- scikit-learn (content-based similarity)
- FastAPI (REST API)
- Streamlit (frontend)
- Render + Streamlit Cloud (deployment)
- Git LFS (large model files)

## Results

| Model | Precision@5 | Recall@5 |
|-------|-------------|----------|
| Popularity Baseline | 0.001 | 0.005 |
| ALS Collaborative Filtering | 0.001 | 0.005 |

Numbers look low — that's expected and honest given the data sparsity. 
The real signal is in category-level relevance and business impact estimation, 
not raw hit rate on a dataset where 97% of users bought once.

## Project Structure
├── app.py                               # FastAPI backend (4 endpoints)

├── streamlit_app.py                     # Streamlit frontend

├── olist_recommendation_notebook.ipynb  # Full analysis

├── saved_models/                        # Trained models (Git LFS)

└── requirements.txt

## What I'd Do With More Time
- Session-based recommendations (better for one-time buyers)
- Add product image embeddings for visual similarity (H&M dataset next)
- A/B test framework to measure actual conversion lift
- User segmentation before recommending (resellers vs regular buyers behave differently)

## Dataset
Brazilian E-Commerce Public Dataset by Olist — 
https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce