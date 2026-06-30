import streamlit as st
import requests
import pandas as pd

API_URL = "https://olist-recommendation-system.onrender.com"

SAMPLE_CUSTOMERS = {
    "Health & Beauty buyer (21 purchases)": "4546caea018ad8c692964e3382debd19",
    "Auto buyer (20 purchases)": "698e1cf81d01a3d389d96145f7fa6df8",
    "Furniture buyer (18 purchases)": "0f5ac8d5c31de21d2f25e24be15bbffb",
    "Telephony buyer (24 purchases)": "c8460e4251689ba205045f3ea17884a1",
    "New user (no history)": "fake_user_test_123"
}

SAMPLE_PRODUCTS = {
    "Garden Tools (R$179)": "52c80cedd4e90108bf4fa6a206ef6b03",
    "Computers Accessories (R$109.9)": "656e0eca68dcecf6a31b8ececfabe3e8",
    "Telephony (R$29.99)": "d34c07a2d817ac73f4caf8c574215fed",
    "Furniture Decor (R$32.99)": "b532349fe46b38fbc7bb3914c1bdae07"
}

st.set_page_config(page_title="Olist Product Recommender", layout="wide")

st.title("🛒 Olist Product Recommendation System")
st.markdown("*Hybrid recommendation engine using ALS Collaborative Filtering + Content-Based Filtering*")
st.divider()

st.sidebar.header("Choose Recommendation Type")
option = st.sidebar.radio(
    "What would you like to do?",
    ["Get Customer Recommendations", "Find Similar Products", "View Popular Products"]
)

# --- Tab 1: Customer Recommendations ---
if option == "Get Customer Recommendations":
    st.header("👤 Personalized Customer Recommendations")
    st.markdown("Enter a customer ID to get personalized product recommendations.")

    selected_customer = st.selectbox(
        "Select a sample customer",
        options=[""] + list(SAMPLE_CUSTOMERS.keys())
    )
    customer_id = st.text_input(
        "Or enter Customer ID manually",
        value=SAMPLE_CUSTOMERS.get(selected_customer, "")
    )
    n = st.slider("Number of recommendations", 3, 10, 5)

    if st.button("Get Recommendations"):
        if customer_id.strip() == "":
            st.warning("Please enter a customer ID")
        else:
            with st.spinner("Fetching recommendations..."):
                response = requests.get(f"{API_URL}/recommend/{customer_id}?n={n}")

            if response.status_code == 200:
                data = response.json()
                st.success(f"Method used: **{data['method']}**")
                st.info(f"Reason: {data['reason']}")

                recs = pd.DataFrame(data['recommendations'])
                recs.columns = ['Product ID', 'Category', 'Price (R$)', 'Average Rating']
                recs.index = recs.index + 1

                st.dataframe(recs, use_container_width=True)

                st.subheader("Category Distribution of Recommendations")
                cat_counts = recs['Category'].value_counts()
                st.bar_chart(cat_counts)
            else:
                st.error("Something went wrong. Check the customer ID.")

# --- Tab 2: Similar Products ---
elif option == "Find Similar Products":
    st.header("🔍 Find Similar Products")
    st.markdown("Enter a product ID to find similar products based on category and price.")

    selected_product = st.selectbox(
        "Select a sample product",
        options=[""] + list(SAMPLE_PRODUCTS.keys())
    )
    product_id = st.text_input(
        "Or enter Product ID manually",
        value=SAMPLE_PRODUCTS.get(selected_product, "")
    )
    n = st.slider("Number of similar products", 3, 10, 5)

    if st.button("Find Similar"):
        if product_id.strip() == "":
            st.warning("Please enter a product ID")
        else:
            with st.spinner("Finding similar products..."):
                response = requests.get(f"{API_URL}/similar/{product_id}?n={n}")

            if response.status_code == 200:
                data = response.json()
                st.success(f"Method used: **content_based**")

                similar = pd.DataFrame(data['similar_products'])
                similar.columns = ['Product ID', 'Category', 'Price (R$)', 'Average Rating']
                similar.index = similar.index + 1

                st.dataframe(similar, use_container_width=True)
            else:
                st.error("Product not found.")

# --- Tab 3: Popular Products ---
elif option == "View Popular Products":
    st.header("🔥 Most Popular Products")
    st.markdown("Top products by purchase frequency across all customers.")

    n = st.slider("Number of products to show", 3, 20, 10)

    if st.button("Show Popular Products"):
        with st.spinner("Loading..."):
            response = requests.get(f"{API_URL}/popular?n={n}")

        if response.status_code == 200:
            data = response.json()
            popular = pd.DataFrame(data['recommendations'])
            popular.columns = ['Product ID', 'Category', 'Price (R$)', 'Average Rating']
            popular.index = popular.index + 1

            st.dataframe(popular, use_container_width=True)

            st.subheader("Category Distribution")
            cat_counts = popular['Category'].value_counts()
            st.bar_chart(cat_counts)
        else:
            st.error("Something went wrong.")

st.divider()
st.markdown("*Built with FastAPI + ALS Collaborative Filtering + Content-Based Filtering on Olist Brazilian E-Commerce Dataset*")