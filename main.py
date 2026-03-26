import streamlit as st
import pandas as pd
import sqlite3
from sklearn.linear_model import LinearRegression
import numpy as np

# ---------------- CONFIG ---------------- #
st.set_page_config(page_title="Amazon Dashboard", layout="wide")
st.title("🛒 Amazon India Sales Dashboard")

# ---------------- DATABASE CONNECTION ---------------- #
conn = sqlite3.connect("amazon.db")
df = pd.read_sql_query("SELECT * FROM sales", conn)

# ---------------- DATA CLEANING ---------------- #
df.drop_duplicates(inplace=True)

df['order_date'] = pd.to_datetime(df['order_date'], errors='coerce')
df['price'] = pd.to_numeric(df['price'], errors='coerce')
df['quantity'] = pd.to_numeric(df['quantity'], errors='coerce')
df['rating'] = pd.to_numeric(df['rating'], errors='coerce')

# CREATE REVENUE
df['revenue'] = df['price'] * df['quantity']

# Remove invalid rows
df = df.dropna(subset=['order_date', 'price', 'quantity', 'revenue'])

df.fillna(method='ffill', inplace=True)

# Extract date parts
df['year'] = df['order_date'].dt.year
df['month'] = df['order_date'].dt.month

# NEW FIX (IMPORTANT)
df['year_month'] = df['order_date'].dt.to_period('M').astype(str)

# ---------------- SIDEBAR ---------------- #
menu = st.sidebar.selectbox("Menu", [
    "Dashboard",
    "Revenue",
    "Customers",
    "Products",
    "Prediction"
])

category = st.sidebar.multiselect(
    "Category",
    df['category'].dropna().unique(),
    default=df['category'].dropna().unique()
)

# SAFE FILTER
filtered_df = df[df['category'].isin(category)]

# ---------------- KPI ---------------- #
col1, col2, col3 = st.columns(3)

col1.metric("Revenue", int(filtered_df['revenue'].sum()))
col2.metric("Orders", len(filtered_df))
col3.metric("Avg Rating", round(filtered_df['rating'].mean(), 2))

st.markdown("---")

# ---------------- DASHBOARD ---------------- #
if menu == "Dashboard":

    st.subheader("Sales Trend")
    trend = filtered_df.groupby('order_date')['revenue'].sum()
    st.line_chart(trend)

    st.subheader("Top Cities")
    st.bar_chart(filtered_df['city'].value_counts())

# ---------------- REVENUE ---------------- #
elif menu == "Revenue":

    st.subheader("Revenue by Category")
    cat = filtered_df.groupby('category')['revenue'].sum().sort_values(ascending=False)
    st.bar_chart(cat)

    st.subheader("Monthly Revenue")

    monthly = filtered_df.groupby('year_month')['revenue'].sum().reset_index()

    if monthly.empty:
        st.warning("No data available for selected filters")
    else:
        monthly = monthly.sort_values('year_month')
        st.line_chart(monthly.set_index('year_month'))

# ---------------- CUSTOMERS ---------------- #
elif menu == "Customers":

    st.subheader("Customer Distribution")
    st.bar_chart(filtered_df['city'].value_counts())

    st.subheader("Payment Methods")
    st.bar_chart(filtered_df['payment_method'].value_counts())

# ---------------- PRODUCTS ---------------- #
elif menu == "Products":

    st.subheader("Top Products")
    st.bar_chart(filtered_df['product_name'].value_counts().head(10))

    st.subheader("Quantity by Category")
    qty = filtered_df.groupby('category')['quantity'].sum()
    st.bar_chart(qty)

# ---------------- PREDICTION ---------------- #
elif menu == "Prediction":

    st.subheader("Sales Forecast")

    filtered_df['date_ordinal'] = filtered_df['order_date'].map(pd.Timestamp.toordinal)

    X = filtered_df[['date_ordinal']]
    y = filtered_df['revenue']

    model = LinearRegression()
    model.fit(X, y)

    future = np.array([[filtered_df['date_ordinal'].max() + i] for i in range(1, 13)])
    pred = model.predict(future)

    st.line_chart(pred)
    st.success("Forecast for next 12 days generated")

# ---------------- CLOSE CONNECTION ---------------- #
conn.close()