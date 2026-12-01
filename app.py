import pandas as pd
import streamlit as st
from chatbot import get_response

# --------------------------------------------------
# Page configuration
# --------------------------------------------------
st.set_page_config(
    page_title="DataMind AI",
    page_icon="📊",
    layout="wide"
)

# --------------------------------------------------
# Application heading
# --------------------------------------------------
st.title("📊 DataMind AI")
st.subheader("Your Intelligent AI Data Analyst")
st.write(
    "Upload data, ask questions and discover meaningful insights "
    "using Artificial Intelligence."
)
st.divider()

# --------------------------------------------------
# Chat history
# --------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --------------------------------------------------
# Dataset upload
# --------------------------------------------------
st.header("📂 Upload Your Dataset")

uploaded_file = st.file_uploader(
    "Upload CSV or Excel file",
    type=["csv", "xlsx"]
)

if uploaded_file is None:
    st.info("Please upload a CSV or Excel dataset to get started.")

else:
    try:
        # Read dataset
        if uploaded_file.name.lower().endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

        st.success("Dataset uploaded successfully!")

        # Dataset preview and information
        st.subheader("Dataset Preview")
        st.dataframe(df.head().astype(str), use_container_width=True)

        st.subheader("Dataset Information")
        info_col1, info_col2 = st.columns(2)
        info_col1.metric("Total Rows", f"{df.shape[0]:,}")
        info_col2.metric("Total Columns", f"{df.shape[1]:,}")

        # --------------------------------------------------
        # Data quality report
        # --------------------------------------------------
        st.divider()
        st.header("📋 Data Quality Report")

        missing = df.isnull().sum()
        duplicates = int(df.duplicated().sum())

        quality_col1, quality_col2, quality_col3 = st.columns(3)
        quality_col1.metric("Total Rows", f"{df.shape[0]:,}")
        quality_col2.metric("Missing Values", f"{int(missing.sum()):,}")
        quality_col3.metric("Duplicate Rows", f"{duplicates:,}")

        quality_df = pd.DataFrame({
            "Column": df.columns,
            "Missing Values": missing.values,
            "Missing Percentage": (
                missing.values / max(len(df), 1) * 100
            ).round(2)
        })
        st.dataframe(quality_df, use_container_width=True)

        # --------------------------------------------------
        # Prepare dataset context for the AI chatbot
        # --------------------------------------------------
        dataset_context = f"""
You are DataMind AI, an intelligent data analyst.
Answer questions using the uploaded dataset information below.
Do not invent figures. If the available information is insufficient,
clearly say so.

DATASET OVERVIEW
Total rows: {df.shape[0]}
Total columns: {df.shape[1]}
Columns: {list(df.columns)}

MISSING VALUES BY COLUMN
{missing.to_string()}

FIRST 10 ROWS
{df.head(10).to_string(index=False)}
"""

        # --------------------------------------------------
        # Sales dataset analysis context
        # --------------------------------------------------
        sales_columns = [
            "Quantity", "UnitPrice", "InvoiceNo",
            "CustomerID", "StockCode", "Country", "InvoiceDate"
        ]

        if all(col in df.columns for col in sales_columns):
            sales_df = df.copy()

            sales_df["Quantity"] = pd.to_numeric(
                sales_df["Quantity"], errors="coerce"
            )
            sales_df["UnitPrice"] = pd.to_numeric(
                sales_df["UnitPrice"], errors="coerce"
            )
            sales_df["InvoiceDate"] = pd.to_datetime(
                sales_df["InvoiceDate"], errors="coerce"
            )

            sales_df = sales_df.dropna(
                subset=["Quantity", "UnitPrice"]
            )
            sales_df = sales_df[
                (sales_df["Quantity"] > 0) &
                (sales_df["UnitPrice"] > 0)
            ].copy()

            sales_df["Revenue"] = (
                sales_df["Quantity"] * sales_df["UnitPrice"]
            )

            total_revenue = float(sales_df["Revenue"].sum())
            total_orders = int(sales_df["InvoiceNo"].nunique())
            total_customers = int(sales_df["CustomerID"].nunique())
            total_products = int(sales_df["StockCode"].nunique())

            country_revenue = sales_df.groupby("Country")["Revenue"].sum()
            if not country_revenue.empty:
                top_revenue_country = str(country_revenue.idxmax())
                top_revenue_amount = float(country_revenue.max())
            else:
                top_revenue_country = "Unavailable"
                top_revenue_amount = 0.0

            country_transactions = (
                sales_df.groupby("Country")["InvoiceNo"].nunique()
            )
            if not country_transactions.empty:
                top_transaction_country = str(country_transactions.idxmax())
                top_transaction_count = int(country_transactions.max())
            else:
                top_transaction_country = "Unavailable"
                top_transaction_count = 0

            # Monthly revenue summary
            monthly_data = sales_df.dropna(subset=["InvoiceDate"]).copy()
            monthly_data["Month"] = (
                monthly_data["InvoiceDate"].dt.to_period("M").astype(str)
            )
            monthly_revenue = monthly_data.groupby("Month")["Revenue"].sum()

            if not monthly_revenue.empty:
                monthly_revenue_text = monthly_revenue.to_string()
                highest_revenue_month = str(monthly_revenue.idxmax())
                highest_month_revenue = float(monthly_revenue.max())
            else:
                monthly_revenue_text = "Unavailable"
                highest_revenue_month = "Unavailable"
                highest_month_revenue = 0.0

            dataset_context += f"""

SALES ANALYSIS
Currency: GBP (£)
Total revenue: £{total_revenue:,.2f}
Total orders (unique invoice numbers): {total_orders}
Total customers (unique customer IDs): {total_customers}
Unique products: {total_products}
Highest revenue country: {top_revenue_country}
Revenue of highest revenue country: £{top_revenue_amount:,.2f}
Country with the most transactions: {top_transaction_country}
Number of transactions in that country: {top_transaction_count}

MONTHLY REVENUE
{monthly_revenue_text}

Highest revenue month: {highest_revenue_month}
Revenue in highest revenue month: £{highest_month_revenue:,.2f}
"""

        # --------------------------------------------------
        # AI chatbot
        # --------------------------------------------------
        st.divider()
        st.header("🤖 Ask DataMind AI")

        user_question = st.chat_input(
            "Ask anything about your dataset..."
        )

        if user_question:
            st.session_state.messages.append({
                "role": "user",
                "content": user_question
            })

            with st.chat_message("user"):
                st.write(user_question)

            with st.chat_message("assistant"):
                with st.spinner("DataMind AI is thinking..."):
                    prompt = f"""
{dataset_context}

USER QUESTION:
{user_question}

Answer clearly and professionally. Use exact figures from the dataset
context when available. If the context does not contain the answer,
explain what information is missing.
"""
                    try:
                        answer = get_response(user_question, df)
                    except Exception as chatbot_error:
                        answer = (
                            "I could not generate a response. "
                            f"Please check the Gemini connection. Details: {chatbot_error}"
                        )

                st.markdown(answer)

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer
            })

        # --------------------------------------------------
        # Data cleaning module
        # --------------------------------------------------
        st.divider()
        st.header("🧹 Data Cleaning Module")
        st.write(
            "Clean your dataset by handling duplicate rows "
            "and missing values."
        )

        remove_duplicates = st.checkbox(
            "Remove duplicate rows", value=True
        )
        fill_missing = st.checkbox(
            "Fill missing values", value=True
        )

        if st.button("🚀 Clean Dataset"):
            cleaned_df = df.copy()
            original_rows = len(cleaned_df)

            if remove_duplicates:
                cleaned_df = cleaned_df.drop_duplicates()

            if fill_missing:
                for col in cleaned_df.columns:
                    if cleaned_df[col].isnull().any():
                        if pd.api.types.is_numeric_dtype(cleaned_df[col]):
                            median_value = cleaned_df[col].median()
                            cleaned_df[col] = cleaned_df[col].fillna(median_value)
                        else:
                            cleaned_df[col] = cleaned_df[col].fillna("Unknown")

            st.success("Dataset cleaning completed!")

            clean_col1, clean_col2, clean_col3 = st.columns(3)
            clean_col1.metric("Original Rows", f"{original_rows:,}")
            clean_col2.metric("Cleaned Rows", f"{len(cleaned_df):,}")
            clean_col3.metric(
                "Rows Removed",
                f"{original_rows - len(cleaned_df):,}"
            )

            st.subheader("Cleaned Dataset Preview")
            st.dataframe(
                cleaned_df.head().astype(str),
                use_container_width=True
            )

            st.subheader("Remaining Missing Values")
            st.write(f"{int(cleaned_df.isnull().sum().sum()):,}")

            csv_data = cleaned_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Download Cleaned Dataset",
                data=csv_data,
                file_name="cleaned_dataset.csv",
                mime="text/csv"
            )

        # --------------------------------------------------
        # Exploratory data analysis
        # --------------------------------------------------
        st.divider()
        st.header("📊 Exploratory Data Analysis")

        required_columns = [
            "Quantity", "UnitPrice", "InvoiceDate",
            "InvoiceNo", "CustomerID", "StockCode",
            "Description", "Country"
        ]

        if all(col in df.columns for col in required_columns):
            analysis_df = df.copy().drop_duplicates()

            analysis_df["Quantity"] = pd.to_numeric(
                analysis_df["Quantity"], errors="coerce"
            )
            analysis_df["UnitPrice"] = pd.to_numeric(
                analysis_df["UnitPrice"], errors="coerce"
            )
            analysis_df["InvoiceDate"] = pd.to_datetime(
                analysis_df["InvoiceDate"], errors="coerce"
            )

            analysis_df = analysis_df.dropna(
                subset=["Quantity", "UnitPrice", "InvoiceDate"]
            )
            analysis_df = analysis_df[
                (analysis_df["Quantity"] > 0) &
                (analysis_df["UnitPrice"] > 0)
            ].copy()

            analysis_df["Revenue"] = (
                analysis_df["Quantity"] * analysis_df["UnitPrice"]
            )

            if not analysis_df.empty:
                total_revenue_eda = analysis_df["Revenue"].sum()
                total_orders_eda = analysis_df["InvoiceNo"].nunique()
                total_customers_eda = analysis_df["CustomerID"].nunique()
                total_products_eda = analysis_df["StockCode"].nunique()

                metric1, metric2, metric3, metric4 = st.columns(4)
                metric1.metric("Total Revenue (£)", f"£{total_revenue_eda:,.2f}")
                metric2.metric("Total Orders", f"{total_orders_eda:,}")
                metric3.metric("Total Customers", f"{total_customers_eda:,}")
                metric4.metric("Unique Products", f"{total_products_eda:,}")

                # Monthly revenue
                st.subheader("📈 Monthly Revenue Trend")
                monthly_sales = (
                    analysis_df.groupby(
                        analysis_df["InvoiceDate"].dt.to_period("M")
                    )["Revenue"].sum()
                )
                monthly_sales.index = monthly_sales.index.astype(str)
                st.line_chart(monthly_sales)

                # Top products
                st.subheader("🏆 Top 10 Products by Revenue")
                top_products = (
                    analysis_df.groupby("Description")["Revenue"]
                    .sum()
                    .nlargest(10)
                    .sort_values()
                )
                st.bar_chart(top_products)

                # Country analysis
                st.subheader("🌍 Top 10 Countries by Revenue")
                country_sales = (
                    analysis_df.groupby("Country")["Revenue"]
                    .sum()
                    .nlargest(10)
                    .sort_values()
                )
                st.bar_chart(country_sales)

                # Customer analysis
                st.subheader("👥 Top 10 Customers by Revenue")
                customer_sales = (
                    analysis_df.groupby("CustomerID")["Revenue"]
                    .sum()
                    .nlargest(10)
                    .sort_values()
                )
                st.bar_chart(customer_sales)

            else:
                st.warning("No valid sales records are available for analysis.")

        else:
            st.info(
                "Sales EDA requires these columns: Quantity, UnitPrice, "
                "InvoiceDate, InvoiceNo, CustomerID, StockCode, "
                "Description and Country."
            )

    except Exception as app_error:
        st.error(f"Application Error: {app_error}")

# --------------------------------------------------
# Sidebar
# --------------------------------------------------
with st.sidebar:
    st.title("DataMind AI")
    st.write("AI-Powered Data Analytics")

    if st.button("Clear Conversation"):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption("Powered by Gemini AI")
