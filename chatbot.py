import os
import pandas as pd
from dotenv import load_dotenv
from google import genai

# Load the API key from the project's .env file.
load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError(
        "Gemini API key not found. Add GEMINI_API_KEY to your .env file."
    )

client = genai.Client(api_key=API_KEY)
MODEL_NAME = "gemini-3.5-flash-lite"


def get_response(user_question, df):
    """
    Answer a question using the uploaded pandas DataFrame.
    The app passes both the question/context and the original DataFrame.
    """
    try:
        if df is None or df.empty:
            return "Please upload a dataset containing data before asking a question."

        data = df.copy()

        # Create a compact, reliable summary for common sales datasets.
        summary_parts = [
            f"Dataset rows: {len(data):,}",
            f"Dataset columns ({len(data.columns)}): {list(data.columns)}",
            f"Missing values by column:\n{data.isnull().sum().to_string()}",
            f"Sample rows:\n{data.head(5).to_string(index=False)}",
        ]

        sales_columns = {
            "Quantity", "UnitPrice", "InvoiceNo",
            "CustomerID", "StockCode", "Country"
        }

        if sales_columns.issubset(data.columns):
            data["Quantity"] = pd.to_numeric(data["Quantity"], errors="coerce")
            data["UnitPrice"] = pd.to_numeric(data["UnitPrice"], errors="coerce")

            sales = data.dropna(subset=["Quantity", "UnitPrice"]).copy()
            sales = sales[
                (sales["Quantity"] > 0) &
                (sales["UnitPrice"] > 0)
            ].copy()
            sales["Revenue"] = sales["Quantity"] * sales["UnitPrice"]

            total_revenue = float(sales["Revenue"].sum())
            total_orders = int(sales["InvoiceNo"].nunique())
            total_customers = int(sales["CustomerID"].nunique())
            total_products = int(sales["StockCode"].nunique())

            country_revenue = (
                sales.groupby("Country")["Revenue"]
                .sum()
                .sort_values(ascending=False)
            )
            country_transactions = (
                sales.groupby("Country")["InvoiceNo"]
                .nunique()
                .sort_values(ascending=False)
            )
            top_products = (
                sales.groupby("Description")["Revenue"]
                .sum()
                .sort_values(ascending=False)
                .head(10)
                if "Description" in sales.columns
                else pd.Series(dtype="float64")
            )
        # Top 5 customers by purchase value
        if "CustomerID" in sales.columns:
            top_customers = (
                sales.groupby("CustomerID")["Revenue"]
                .sum()
                .sort_values(ascending=False)
                .head(5)
            )

            summary_parts.append(
                "TOP 5 CUSTOMERS BY PURCHASE VALUE:\n"
                + top_customers.to_string()
            )
                   # Unique customers by country
        if "Country" in sales.columns and "CustomerID" in sales.columns:
            country_customers = (
                sales.groupby("Country")["CustomerID"]
                .nunique()
                .sort_values(ascending=False)
                .head(10)
            )

            summary_parts.append(
                "UNIQUE CUSTOMERS BY COUNTRY:\n"
                + country_customers.to_string()
            )
            summary_parts.extend([
                "\nSALES ANALYSIS (positive quantity and unit price only):",
                f"Total revenue: £{total_revenue:,.2f}",
                f"Unique orders: {total_orders:,}",
                f"Unique customers: {total_customers:,}",
                f"Unique products: {total_products:,}",
                "Top 10 countries by revenue:\n" + country_revenue.head(10).to_string(),
                "Top 10 countries by unique invoice count:\n" +
                country_transactions.head(10).to_string(),
                "Top 10 products by revenue:\n" + top_products.to_string(),
            ])

            if not country_revenue.empty:
                summary_parts.append(
                    f"Highest revenue country: {country_revenue.index[0]} "
                    f"(£{country_revenue.iloc[0]:,.2f})"
                )

            if not country_transactions.empty:
                summary_parts.append(
                    f"Country with most transactions: {country_transactions.index[0]} "
                    f"({int(country_transactions.iloc[0]):,} unique invoices)"
                )

            if "InvoiceDate" in sales.columns:
                sales["InvoiceDate"] = pd.to_datetime(
                    sales["InvoiceDate"], errors="coerce"
                )
                monthly_data = sales.dropna(subset=["InvoiceDate"]).copy()
                monthly_data["Month"] = (
                    monthly_data["InvoiceDate"].dt.to_period("M").astype(str)
                )
                monthly_revenue = monthly_data.groupby("Month")["Revenue"].sum()

                summary_parts.append(
                    "Monthly revenue:\n" + monthly_revenue.to_string()
                )
                if not monthly_revenue.empty:
                    best_month = monthly_revenue.idxmax()
                    summary_parts.append(
                        f"Highest revenue month: {best_month} "
                        f"(£{monthly_revenue.max():,.2f})"
                    )

        dataset_summary = "\n\n".join(summary_parts)

        prompt = f"""
You are DataMind AI, an accurate and professional data analyst.

Use the user's supplied dataset context and the computed dataset summary below.
Treat the computed figures as the source of truth. Do not invent numbers.
When reporting revenue, use GBP (£).
If the requested answer cannot be determined from the available data,
state what information is missing.
Explain calculations briefly when useful.

COMPUTED DATASET SUMMARY:
{dataset_summary}

USER QUESTION AND ADDITIONAL CONTEXT:
{user_question}
"""

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt
        )

        answer = getattr(response, "text", None)
        if not answer:
            return "Gemini returned an empty response. Please try asking the question again."

        return answer

    except Exception as error:
        return (
            "DataMind AI could not process that question. "
            f"Error details: {error}"
        )
