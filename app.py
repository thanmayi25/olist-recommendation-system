from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import pickle
import numpy as np
import pandas as pd
import scipy.sparse as sp

app = FastAPI(title="Olist Product Recommendation API")

# Allow all origins (for Streamlit frontend to call this API)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# Load all saved models and data
print("Loading models...")
with open('saved_models/als_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('saved_models/user_mapping.pkl', 'rb') as f:
    user_mapping = pickle.load(f)

with open('saved_models/item_mapping.pkl', 'rb') as f:
    item_mapping = pickle.load(f)

with open('saved_models/user_mapping_rev.pkl', 'rb') as f:
    user_mapping_rev = pickle.load(f)

with open('saved_models/item_mapping_rev.pkl', 'rb') as f:
    item_mapping_rev = pickle.load(f)

product_features = pd.read_csv('saved_models/product_features.csv')
train_matrix = sp.load_npz('saved_models/train_matrix.npz')

# Build popularity ranking
popularity = product_features['product_id'].value_counts()
print("Models loaded successfully!")


# --- Helper functions ---

def recommend_popular(n=5):
    top = product_features['product_id'].value_counts().head(n).index.tolist()
    return product_features[product_features['product_id'].isin(top)][
        ['product_id', 'product_category_name_english', 'price', 'avg_rating']   # ← added avg_rating
    ].to_dict(orient='records')

def recommend_als(customer_unique_id, n=5):
    user_idx = user_mapping_rev[customer_unique_id]
    rec_indices, scores = model.recommend(
        user_idx,
        train_matrix[user_idx],
        N=n,
        filter_already_liked_items=True
    )
    rec_products = [item_mapping[i] for i in rec_indices]
    results = product_features[product_features['product_id'].isin(rec_products)][
        ['product_id', 'product_category_name_english', 'price', 'avg_rating']   # ← added avg_rating
    ]
    results = results.sort_values('avg_rating', ascending=False)   # ← added re-rank, matches your notebook logic
    return results.to_dict(orient='records')

# --- API Endpoints ---

@app.get("/")
def root():
    return {"message": "Olist Recommendation API is running"}


@app.get("/recommend/{customer_id}")
def recommend(customer_id: str, n: int = 5):
    """
    Get product recommendations for a customer.
    Returns ALS recommendations for known users,
    popularity fallback for unknown users.
    """
    if customer_id not in user_mapping_rev:
        return {
            "customer_id": customer_id,
            "method": "popularity_fallback",
            "reason": "New or unknown user — showing most popular items",
            "recommendations": recommend_popular(n)
        }

    return {
        "customer_id": customer_id,
        "method": "als_collaborative_filtering",
        "reason": "Personalized recommendations based on purchase history",
        "recommendations": recommend_als(customer_id, n)
    }


@app.get("/similar/{product_id}")
def similar_products(product_id: str, n: int = 5):
    """
    Get content-based similar products for a given product.
    """
    from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
    from sklearn.metrics.pairwise import cosine_similarity

    pf = product_features.dropna(subset=['product_category_name_english']).reset_index(drop=True)

    ohe = OneHotEncoder()
    cat_encoded = ohe.fit_transform(pf[['product_category_name_english']]).toarray()

    scaler = MinMaxScaler()
    price_scaled = scaler.fit_transform(pf[['price']])
    rating_scaled = scaler.fit_transform(pf[['avg_rating']])

    content_features = np.hstack([cat_encoded, price_scaled, rating_scaled])

    idx_list = pf[pf['product_id'] == product_id].index.tolist()
    if not idx_list:
        return {"error": "Product not found"}

    idx = idx_list[0]
    target = content_features[idx].reshape(1, -1)
    sims = cosine_similarity(target, content_features)[0]
    similar_indices = sims.argsort()[::-1][1:n+1]

    results = pf.iloc[similar_indices][['product_id', 'product_category_name_english', 'price', 'avg_rating']]
    return {
        "product_id": product_id,
        "method": "content_based",
        "similar_products": results.to_dict(orient='records')
    }

@app.get("/popular")
def popular(n: int = 5):
    """Get most popular products overall"""
    return {
        "method": "popularity",
        "recommendations": recommend_popular(n)
    }