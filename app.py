"""
=====================================================================
PRODUCT RECOMMENDATION SYSTEM (Product-Based Collaborative Filtering)
=====================================================================
Streamlit application that:
  1. Ingests a single Sales transactional CSV (extended schema with
     client / category / region / wilaya dimensions)
  2. Cleans transaction types (returns -> negative quantity)
  3. Builds a product-client interaction matrix (client = Oid-2)
  4. Computes product-product cosine similarity
  5. Recommends top-N similar products for a selected product
  6. Provides filtering (min transactions, date range, category, region,
     wilaya) + visual dashboards

Run:
    streamlit run app.py
=====================================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Product Recommendation System",
    page_icon="🛒",
    layout="wide"
)

# ---------------------------------------------------------------------------
# CONSTANTS
# ---------------------------------------------------------------------------
# Sales transaction type codes
SALES_TYPES = {10: 1, 12: -1}     # 10 = sale (+), 12 = return (-)

# Columns that MUST exist for the core logic to work
CORE_REQUIRED_COLUMNS = ["Oid", "Code", "Label1", "Date", "Type", "Quantity"]

# Extended columns (client / category / region / wilaya). Optional — if
# missing, related filters/features are simply hidden instead of crashing.
EXTENDED_COLUMNS = {
    "Oid-2": "Client ID",
    "Code-2": "Client Code",
    "Label1-2": "Client Name",
    "Label1-3": "Category",
    "Label1-4": "Region",
    "Label1-5": "Wilaya",
    "Amount": "Amount",
}


# ---------------------------------------------------------------------------
# 1. DATA LOADING & VALIDATION
# ---------------------------------------------------------------------------
def load_csv(uploaded_file):
    """Safely load an uploaded CSV file into a pandas DataFrame."""
    if uploaded_file is None:
        return None
    try:
        return pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"❌ Error reading file: {e}")
        return None


def validate_columns(df, source_name):
    """Validate only the CORE required columns. Extended columns are optional."""
    missing = [col for col in CORE_REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        st.error(f"❌ {source_name} dataset is missing required columns: {missing}")
        return False
    return True


def detect_available_extended_columns(df):
    """Return which of the optional extended columns are actually present."""
    return [col for col in EXTENDED_COLUMNS if col in df.columns]


# ---------------------------------------------------------------------------
# 2. CLEANING
# ---------------------------------------------------------------------------
def clean_dataset(df, type_map, source_label):
    """
    Clean the sales dataset:
      - Convert Date to datetime
      - Drop rows with nulls in core critical columns
      - Convert Quantity sign based on transaction Type (returns -> negative)
      - Preserve + null-fill extended dimension columns (client/category/
        region/wilaya) so rows aren't lost just because a dimension is blank
    """
    df = df.copy()

    # --- Convert Date column safely ---
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    # --- Drop rows with nulls in CORE essential columns only ---
    df = df.dropna(subset=CORE_REQUIRED_COLUMNS)

    # --- Keep only known transaction types ---
    df = df[df["Type"].isin(type_map.keys())]

    # --- Ensure Quantity is numeric ---
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df = df.dropna(subset=["Quantity"])

    # --- Ensure Amount is numeric if present ---
    if "Amount" in df.columns:
        df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce").fillna(0)

    # --- Fill nulls in extended dimension columns so rows aren't lost ---
    for col in EXTENDED_COLUMNS:
        if col in df.columns and col != "Amount":
            df[col] = df[col].fillna("Unknown")

    # --- Apply sign transformation: returns become negative ---
    df["SignedQuantity"] = df.apply(
        lambda row: row["Quantity"] * type_map[row["Type"]], axis=1
    )
    if "Amount" in df.columns:
        df["SignedAmount"] = df.apply(
            lambda row: row["Amount"] * type_map[row["Type"]], axis=1
        )

    df["Source"] = source_label
    return df


# ---------------------------------------------------------------------------
# 3. INTERACTION MATRIX
# ---------------------------------------------------------------------------
def build_interaction_matrix(df, product_col, entity_col):
    """
    Build a product-client interaction matrix.
    Rows = products, Columns = entity_col (client), Values = summed
    signed quantity. entity_col is 'Oid-2' (client id) if available,
    otherwise falls back to 'Oid'.
    """
    interaction = (
        df.groupby([product_col, entity_col])["SignedQuantity"]
          .sum()
          .reset_index()
    )

    matrix = interaction.pivot_table(
        index=product_col,
        columns=entity_col,
        values="SignedQuantity",
        fill_value=0
    )
    return matrix


# ---------------------------------------------------------------------------
# 4. SIMILARITY MODEL
# ---------------------------------------------------------------------------
def compute_similarity_matrix(interaction_matrix):
    """Compute product-product cosine similarity from the interaction matrix."""
    sim_array = cosine_similarity(interaction_matrix.values)
    return pd.DataFrame(
        sim_array,
        index=interaction_matrix.index,
        columns=interaction_matrix.index
    )


def get_top_n_recommendations(similarity_df, product, top_n=5, min_transactions=None, transaction_counts=None):
    """Retrieve top-N most similar products to a given product."""
    if product not in similarity_df.columns:
        return pd.DataFrame(columns=["Product", "Similarity Score"])

    scores = similarity_df[product].drop(labels=[product], errors="ignore")

    if min_transactions is not None and transaction_counts is not None:
        valid_products = transaction_counts[transaction_counts >= min_transactions].index
        scores = scores[scores.index.isin(valid_products)]

    top_scores = scores.sort_values(ascending=False).head(top_n)
    result = top_scores.reset_index()
    result.columns = ["Product", "Similarity Score"]
    return result


# ---------------------------------------------------------------------------
# 5. VISUALIZATIONS
# ---------------------------------------------------------------------------
def plot_recommendation_bar(recommendations_df):
    """Bar chart of top-N recommended products by similarity score."""
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(
        data=recommendations_df,
        x="Similarity Score",
        y="Product",
        hue="Product",
        palette="viridis",
        legend=False,
        ax=ax
    )
    ax.set_xlabel("Similarity Score")
    ax.set_ylabel("Product")
    ax.set_title("Top Similar Products")
    fig.tight_layout()
    return fig


def plot_similarity_heatmap(similarity_df, sample_size=15):
    """Heatmap of a sample of the product similarity matrix."""
    sample_products = similarity_df.index[:sample_size]
    sample_matrix = similarity_df.loc[sample_products, sample_products]

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(sample_matrix, cmap="coolwarm", annot=False, ax=ax)
    ax.set_title(f"Product Similarity Heatmap (sample of {sample_size})")
    fig.tight_layout()
    return fig


def plot_most_frequent_products(df, product_col, top_n=10):
    """Bar chart of most frequent products by transaction count."""
    freq = df[product_col].value_counts().head(top_n).reset_index()
    freq.columns = [product_col, "Transaction Count"]

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(
        data=freq,
        x="Transaction Count",
        y=product_col,
        hue=product_col,
        palette="magma",
        legend=False,
        ax=ax
    )
    ax.set_title(f"Top {top_n} Most Frequent Products")
    fig.tight_layout()
    return fig


def plot_quantity_by_dimension(df, dimension_col, dimension_label, top_n=10):
    """Net signed quantity aggregated by a chosen dimension (Region/Wilaya)."""
    agg = (
        df.groupby(dimension_col)["SignedQuantity"]
          .sum()
          .sort_values(ascending=False)
          .head(top_n)
          .reset_index()
    )
    agg.columns = [dimension_label, "Net Quantity"]

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(
        data=agg,
        x="Net Quantity",
        y=dimension_label,
        hue=dimension_label,
        palette="crest",
        legend=False,
        ax=ax
    )
    ax.set_title(f"Net Quantity by {dimension_label} (Top {top_n})")
    fig.tight_layout()
    return fig


def plot_sales_trend(df, freq="M"):
    """Net signed quantity over time (monthly by default)."""
    trend = (
        df.set_index("Date")
          .resample(freq)["SignedQuantity"]
          .sum()
          .reset_index()
    )

    fig, ax = plt.subplots(figsize=(10, 4))
    sns.lineplot(data=trend, x="Date", y="SignedQuantity", marker="o", ax=ax)
    ax.axhline(0, color="gray", linestyle="--", linewidth=1)
    ax.set_title("Net Quantity Trend Over Time")
    ax.set_ylabel("Net Quantity")
    fig.tight_layout()
    return fig


def plot_top_clients(df, entity_col, top_n=10):
    """
    NEW: Top clients by number of transactions. Since clients are now the
    core of the interaction matrix, it's useful to see who's driving signal.
    """
    freq = df[entity_col].value_counts().head(top_n).reset_index()
    freq.columns = [entity_col, "Transaction Count"]

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(
        data=freq,
        x="Transaction Count",
        y=entity_col,
        hue=entity_col,
        palette="flare",
        legend=False,
        ax=ax
    )
    ax.set_title(f"Top {top_n} Clients by Transaction Count")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# MAIN APP
# ---------------------------------------------------------------------------
def main():
    st.title("🛒 Product Recommendation System")
    st.caption("Product-based collaborative filtering using cosine similarity on sales transactional data")

    # -----------------------------------------------------------------
    # SIDEBAR - Data upload (sales only)
    # -----------------------------------------------------------------
    st.sidebar.header("📥 Data Upload")
    sales_file = st.sidebar.file_uploader("Upload Sales CSV", type=["csv"])

    st.sidebar.header("⚙️ Settings")
    product_col_choice = st.sidebar.selectbox(
        "Select product identifier column",
        options=["Label1", "Code"],
        index=0
    )
    top_n = st.sidebar.slider("Number of recommendations (Top N)", min_value=1, max_value=20, value=5)
    min_transactions = st.sidebar.number_input(
        "Minimum transactions filter (optional)", min_value=0, value=0, step=1
    )

    if sales_file is None:
        st.info("⬅️ Please upload the Sales CSV file from the sidebar to begin.")
        st.stop()

    sales_raw = load_csv(sales_file)
    if sales_raw is None:
        st.stop()

    if not validate_columns(sales_raw, "Sales"):
        st.stop()

    # -----------------------------------------------------------------
    # CLEAN (must happen BEFORE any filter reads from sales_df)
    # -----------------------------------------------------------------
    sales_df = clean_dataset(sales_raw, SALES_TYPES, "sale")

    if sales_df.empty:
        st.error("❌ No valid transactions found after cleaning. Please check your data.")
        st.stop()

    available_extended = detect_available_extended_columns(sales_df)

    # -----------------------------------------------------------------
    # SIDEBAR - Category / Region / Wilaya filters (only shown if the
    # columns actually exist in the uploaded data)
    # -----------------------------------------------------------------
    
    # -----------------------------------------------------------------
    # SIDEBAR - Category / Region / Wilaya filters (multi-select, only
    # shown if the columns actually exist in the uploaded data)
    # -----------------------------------------------------------------
    st.sidebar.header("🌍 Dimension Filters")

    category_options = sorted(sales_df["Label1-3"].dropna().unique().tolist()) if "Label1-3" in available_extended else []
    region_options = sorted(sales_df["Label1-4"].dropna().unique().tolist()) if "Label1-4" in available_extended else []
    wilaya_options = sorted(sales_df["Label1-5"].dropna().unique().tolist()) if "Label1-5" in available_extended else []

    category_choice = []
    region_choice = []
    wilaya_choice = []

    if category_options:
        category_choice = st.sidebar.multiselect(
            "Category (leave empty = all)",
            options=category_options,
            default=[]
        )
    if region_options:
        region_choice = st.sidebar.multiselect(
            "Region (leave empty = all)",
            options=region_options,
            default=[]
        )
    if wilaya_options:
        wilaya_choice = st.sidebar.multiselect(
            "Wilaya (leave empty = all)",
            options=wilaya_options,
            default=[]
        )

    # Apply dimension filters — empty selection means "no filter" (= all)
    if category_choice:
        sales_df = sales_df[sales_df["Label1-3"].isin(category_choice)]
    if region_choice:
        sales_df = sales_df[sales_df["Label1-4"].isin(region_choice)]
    if wilaya_choice:
        sales_df = sales_df[sales_df["Label1-5"].isin(wilaya_choice)]

    if sales_df.empty:
        st.warning("⚠️ No transactions match the selected Category/Region/Wilaya combination.")
        st.stop()



    # Apply dimension filters
    if category_choice:
        sales_df = sales_df[sales_df["Label1-3"].isin(category_choice)]
    if region_choice:
        sales_df = sales_df[sales_df["Label1-4"].isin(region_choice)]
    if wilaya_choice:
        sales_df = sales_df[sales_df["Label1-5"].isin(wilaya_choice)]


    if sales_df.empty:
        st.warning("⚠️ No transactions match the selected Category/Region/Wilaya combination.")
        st.stop()

    # -----------------------------------------------------------------
    # OPTIONAL DATE RANGE FILTER
    # -----------------------------------------------------------------
    st.sidebar.header("📅 Date Range Filter (optional)")
    min_date = sales_df["Date"].min().date()
    max_date = sales_df["Date"].max().date()
    date_range = st.sidebar.date_input(
        "Filter transactions by date",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = date_range
        sales_df = sales_df[
            (sales_df["Date"].dt.date >= start_date) &
            (sales_df["Date"].dt.date <= end_date)
        ]

    if sales_df.empty:
        st.warning("⚠️ No transactions found in the selected date range.")
        st.stop()

    # -----------------------------------------------------------------
    # DATA PREVIEW SECTION
    # -----------------------------------------------------------------
    st.header("1️⃣ Data Preview")

    with st.expander("🔗 Raw Sales Dataset", expanded=False):
        st.dataframe(sales_df.head(50), use_container_width=True)
        st.caption(f"Total rows: {len(sales_df):,}")

    with st.expander("🧹 Cleaned Dataset (Signed Quantities)", expanded=True):
        base_cols = ["Oid", product_col_choice, "Date", "Type", "Quantity", "SignedQuantity", "Source"]
        extra_cols = [c for c in ["Oid-2", "Label1-2", "Label1-3", "Label1-4", "Label1-5"] if c in sales_df.columns]
        st.dataframe(sales_df[base_cols + extra_cols].head(50), use_container_width=True)
        st.caption(f"Total cleaned rows: {len(sales_df):,}")

    # -----------------------------------------------------------------
    # BUILD INTERACTION MATRIX + SIMILARITY MODEL
    # -----------------------------------------------------------------
    # Clients (Oid-2) are what matter for similarity — fall back to Oid
    # only if Oid-2 isn't present in the uploaded file.
    entity_col = "Oid-2" if "Oid-2" in sales_df.columns else "Oid"

    interaction_matrix = build_interaction_matrix(sales_df, product_col_choice, entity_col)

    if interaction_matrix.shape[0] < 2:
        st.error("❌ Not enough distinct products to compute similarity. Need at least 2.")
        st.stop()

    similarity_df = compute_similarity_matrix(interaction_matrix)
    transaction_counts = sales_df[product_col_choice].value_counts()

    # -----------------------------------------------------------------
    # PRODUCT SELECTOR
    # -----------------------------------------------------------------
    st.header("2️⃣ Select a Product")
    all_products = sorted(interaction_matrix.index.astype(str).tolist())
    selected_product = st.selectbox("Choose a product to get recommendations for:", options=all_products)

    # -----------------------------------------------------------------
    # RECOMMENDATIONS SECTION
    # -----------------------------------------------------------------
    st.header("3️⃣ Recommended Products")
    min_tx_filter = min_transactions if min_transactions > 0 else None

    recommendations = get_top_n_recommendations(
        similarity_df,
        selected_product,
        top_n=top_n,
        min_transactions=min_tx_filter,
        transaction_counts=transaction_counts
    )

    if recommendations.empty:
        st.warning("⚠️ No recommendations found. Try lowering the minimum transactions filter.")
    else:
        st.dataframe(recommendations, use_container_width=True)
        st.subheader("📊 Similarity Bar Chart")
        st.pyplot(plot_recommendation_bar(recommendations))

    # -----------------------------------------------------------------
    # ADDITIONAL DASHBOARDS
    # -----------------------------------------------------------------
    st.header("4️⃣ Additional Insights")

    tab_labels = ["🔥 Similarity Heatmap", "📈 Most Frequent Products", "📅 Sales Trend"]
    if entity_col in sales_df.columns:
        tab_labels.append("👥 Top Clients")
    if "Label1-4" in sales_df.columns:
        tab_labels.append("🗺️ By Region")
    if "Label1-5" in sales_df.columns:
        tab_labels.append("📍 By Wilaya")

    tabs = st.tabs(tab_labels)

    with tabs[0]:
        sample_size = min(15, interaction_matrix.shape[0])
        st.pyplot(plot_similarity_heatmap(similarity_df, sample_size=sample_size))

    with tabs[1]:
        st.pyplot(plot_most_frequent_products(sales_df, product_col_choice, top_n=10))

    with tabs[2]:
        st.pyplot(plot_sales_trend(sales_df, freq="M"))

    tab_idx = 3
    if entity_col in sales_df.columns:
        with tabs[tab_idx]:
            st.pyplot(plot_top_clients(sales_df, entity_col, top_n=10))
        tab_idx += 1

    if "Label1-4" in sales_df.columns:
        with tabs[tab_idx]:
            st.pyplot(plot_quantity_by_dimension(sales_df, "Label1-4", "Region", top_n=10))
        tab_idx += 1

    if "Label1-5" in sales_df.columns:
        with tabs[tab_idx]:
            st.pyplot(plot_quantity_by_dimension(sales_df, "Label1-5", "Wilaya", top_n=10))


if __name__ == "__main__":
    main()