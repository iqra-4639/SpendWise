
import streamlit as st
import pandas as pd

import sys
from pathlib import Path

# Add the main SpendWise project folder to Python's search path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

from spending_patterns import analyze_spending_patterns
from expense_prediction import train_and_evaluate
# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="SpendWise | Finance Dashboard",
    page_icon="💗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# PASTEL THEME
# --------------------------------------------------

st.markdown("""
<style>

/* Main background */

.stApp {
    background-color: #FCF9FD;
    color: #403B50;
}

.block-container {
    max-width: 1550px;
    padding: 2rem 2.5rem 3rem 2.5rem;
}

/* Headings */

h1, h2, h3, h4 {
    color: #51445F !important;
    font-weight: 750 !important;
}

p, label {
    color: #898397;
}

/* Sidebar */

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #F2EAFB 0%,
        #FCEEF4 55%,
        #EAF6F0 100%
    );
    border-right: 1px solid #E9DFEF;
}

[data-testid="stSidebar"] > div {
    padding: 1.5rem 1.1rem;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #695581 !important;
}

[data-testid="stSidebar"] [data-testid="stMetric"] {
    background: rgba(255,255,255,0.75);
    border: 1px solid #E8DDF0;
    border-radius: 13px;
    padding: 12px;
}

/* Brand */

.brand {
    color: #8067B1;
    font-size: 28px;
    font-weight: 850;
}

.brand-caption {
    color: #93869F;
    font-size: 12px;
}

/* Cards */

div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFFFF;
    border: 1px solid #EEE5F0;
    border-radius: 16px;
    box-shadow: 0 4px 15px rgba(91, 69, 111, 0.045);
    transition: all 0.2s ease;
}

div[data-testid="stVerticalBlockBorderWrapper"]:hover {
    border-color: #D9C8E9;
    box-shadow: 0 7px 20px rgba(91, 69, 111, 0.08);
}

/* Metrics */

[data-testid="stMetric"] {
    padding: 7px 5px;
}

[data-testid="stMetricLabel"] {
    color: #898397 !important;
    font-size: 13px !important;
    font-weight: 650 !important;
}

[data-testid="stMetricValue"] {
    color: #51445F !important;
    font-size: clamp(19px, 2vw, 27px) !important;
    font-weight: 800 !important;
    overflow-wrap: anywhere;
}

/* Buttons */

.stButton > button,
.stDownloadButton > button {
    background: #F0E9F9;
    color: #755D98;
    border: 1px solid #E0D4ED;
    border-radius: 11px;
    font-weight: 700;
    min-height: 40px;
    transition: all 0.2s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #E6DAF5;
    border-color: #C6B1E2;
    color: #634A8C;
    transform: translateY(-2px);
}

/* Input fields */

.stTextInput input,
.stDateInput input,
.stSelectbox div[data-baseweb="select"] {
    border-radius: 10px;
    border-color: #E7DFEB;
}

/* Tabs */

.stTabs [data-baseweb="tab-list"] {
    gap: 10px;
    border-bottom: 1px solid #EEE7F1;
}

.stTabs [data-baseweb="tab"] {
    padding: 12px 16px;
    color: #91879C;
    font-weight: 700;
}

.stTabs [aria-selected="true"] {
    color: #8067B1 !important;
    border-bottom: 3px solid #B8A5E3;
}

/* Dataframe */

[data-testid="stDataFrame"] {
    border: 1px solid #EEE5F0;
    border-radius: 13px;
    overflow: hidden;
}

/* Dividers */

hr {
    border-color: #EEE7F1 !important;
}

/* Responsive layout */

@media (max-width: 768px) {

    .block-container {
        padding: 1rem 1rem 2rem 1rem;
    }

    [data-testid="stMetricValue"] {
        font-size: 19px !important;
    }

    .stTabs [data-baseweb="tab"] {
        padding: 10px 8px;
        font-size: 12px;
    }

}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

@st.cache_data
def load_data():

    df = pd.read_csv("data/Personal_Finance_Dataset.csv")

    df["Date"] = pd.to_datetime(df["Date"])

    return df


df = load_data()

if df.empty:
    st.error("No transaction records found.")
    st.stop()

# --------------------------------------------------
# AI ANALYSIS AND PREDICTION
# --------------------------------------------------

@st.cache_data(show_spinner=False)
def get_spending_insights(data):
    return analyze_spending_patterns(data)


@st.cache_data(show_spinner=False)
def get_prediction_results(data):
    return train_and_evaluate(data)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

min_date = df["Date"].min().date()
max_date = df["Date"].max().date()

with st.sidebar:

    st.markdown(
        '<div class="brand">💗 SpendWise</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="brand-caption">Personal Finance Analytics</div>',
        unsafe_allow_html=True
    )

    st.divider()

    st.subheader("Dashboard Filters")

    if "date_filter" not in st.session_state:
        st.session_state["date_filter"] = (
            min_date,
            max_date
        )

    if st.button("↺ Reset All Filters", use_container_width=True):

        st.session_state["date_filter"] = (
            min_date,
            max_date
        )

        st.rerun()

    date_range = st.date_input(
        "Select Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
        key="date_filter"
    )

    st.divider()

    st.caption("YOUR DATASET")

    st.metric(
        "Total Transactions",
        f"{len(df):,}"
    )

    st.caption(
        f"Available period: {min_date} to {max_date}"
    )

    st.divider()

    st.caption("💗 SpendWise v1.0")
    st.caption("Personal Finance Analysis")


# --------------------------------------------------
# DATE FILTERING
# --------------------------------------------------

if isinstance(date_range, (tuple, list)) and len(date_range) == 2:

    start_date, end_date = date_range

    filtered_df = df[
        (df["Date"].dt.date >= start_date) &
        (df["Date"].dt.date <= end_date)
    ].copy()

else:

    filtered_df = df.copy()


# --------------------------------------------------
# FINANCIAL CALCULATIONS
# --------------------------------------------------

expenses = filtered_df[
    filtered_df["Type"] == "Expense"
]

income = filtered_df[
    filtered_df["Type"] == "Income"
]

total_expenses = expenses["Amount"].sum()
total_income = income["Amount"].sum()

balance = total_income - total_expenses

transaction_count = len(filtered_df)


# --------------------------------------------------
# WELCOME SECTION
# --------------------------------------------------

with st.container(border=True):

    st.caption("PERSONAL FINANCE DASHBOARD")

    st.title("Welcome to SpendWise ✨")

    st.write(
        "Your money, your goals, your peace of mind. "
        "Explore your spending patterns, monitor your income "
        "and make smarter financial decisions."
    )


# --------------------------------------------------
# TABS
# --------------------------------------------------

overview_tab, ai_tab, transactions_tab = st.tabs(
    [
        "🌷 Financial Overview",
        "🤖 AI Insights & Predictions",
        "📋 Transactions"
    ]
)


# ==================================================
# FINANCIAL OVERVIEW
# ==================================================

with overview_tab:

    st.subheader("Your Financial Snapshot")

    st.caption(
        "A quick look at your financial activity for the selected period."
    )

    # Financial metrics

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        with st.container(border=True):

            st.markdown("💸")

            st.metric(
                "Total Expenses",
                f"{total_expenses:,.2f}"
            )

            st.caption("Money spent")

    with col2:

        with st.container(border=True):

            st.markdown("💰")

            st.metric(
                "Total Income",
                f"{total_income:,.2f}"
            )

            st.caption("Money received")

    with col3:

        with st.container(border=True):

            st.markdown("🌸")

            st.metric(
                "Net Balance",
                f"{balance:,.2f}",
                delta="Surplus" if balance >= 0 else "Deficit",
                delta_color="normal" if balance >= 0 else "inverse"
            )

            st.caption("Income minus expenses")

    with col4:

        with st.container(border=True):

            st.markdown("🧾")

            st.metric(
                "Transactions",
                f"{transaction_count:,}"
            )

            st.caption("Selected period")


    # --------------------------------------------------
    # QUICK INSIGHTS
    # --------------------------------------------------

    st.subheader("✨ Quick Insights")

    if not expenses.empty:

        category_totals = (
            expenses.groupby("Category")["Amount"]
            .sum()
            .sort_values(ascending=False)
        )

        highest_category = category_totals.index[0]
        highest_amount = category_totals.iloc[0]

        monthly_totals = (
            expenses.set_index("Date")["Amount"]
            .resample("MS")
            .sum()
        )

        average_monthly = monthly_totals.mean()
        largest_transaction = expenses["Amount"].max()

    else:

        highest_category = "No data"
        highest_amount = 0
        average_monthly = 0
        largest_transaction = 0

    insight1, insight2, insight3 = st.columns(3)

    with insight1:

        with st.container(border=True):

            st.markdown("🏆 **Highest Expense Category**")

            st.subheader(str(highest_category))

            st.caption("Category with highest total spending")

    with insight2:

        with st.container(border=True):

            st.markdown("💳 **Highest Category Spending**")

            st.subheader(f"{highest_amount:,.2f}")

            st.caption("Total amount spent in this category")

    with insight3:

        with st.container(border=True):

            st.markdown("📅 **Average Monthly Expenses**")

            st.subheader(f"{average_monthly:,.2f}")

            st.caption("Average spending per recorded month")


    col_a, col_b = st.columns(2)

    with col_a:

        with st.container(border=True):

            st.metric(
                "Largest Single Expense",
                f"{largest_transaction:,.2f}"
            )

    with col_b:

        with st.container(border=True):

            st.metric(
                "Income Transactions",
                f"{len(income):,}"
            )


    st.divider()


    # --------------------------------------------------
    # MONTHLY EXPENSE TREND
    # ORIGINAL WORKING CHART LOGIC
    # --------------------------------------------------

    st.subheader("📈 Monthly Expense Trend")

    if not expenses.empty:

        monthly_expenses = (
            expenses.set_index("Date")["Amount"]
            .resample("MS")
            .sum()
        )

        monthly_expenses.index = (
            monthly_expenses.index.strftime("%Y-%m")
        )

        st.line_chart(
            monthly_expenses,
            x_label="Month",
            y_label="Expense Amount",
            color="#B8A5E3"
        )

    else:

        st.info(
            "No expense records available for this period."
        )


    st.divider()


    # --------------------------------------------------
    # CATEGORY ANALYSIS
    # ORIGINAL WORKING CHART LOGIC
    # --------------------------------------------------

    st.subheader("🎨 Category-wise Expense Analysis")

    if not expenses.empty:

        category_expenses = (
            expenses.groupby("Category")["Amount"]
            .sum()
            .sort_values(ascending=False)
        )

        st.bar_chart(
            category_expenses,
            x_label="Category",
            y_label="Total Expenses",
            color="#E9A9C5"
        )

    else:

        st.info("No category data available.")


    st.divider()


    # --------------------------------------------------
    # INCOME VS EXPENSES
    # ORIGINAL WORKING CHART LOGIC
    # --------------------------------------------------

    st.subheader("⚖️ Income vs Expenses")

    comparison = pd.DataFrame({
        "Amount": [total_income, total_expenses]
    }, index=["Income", "Expenses"])

    st.bar_chart(
        comparison,
        y="Amount",
        color="#9ACDBB"
    )


# ==================================================
# AI INSIGHTS AND EXPENSE PREDICTION
# ==================================================

with ai_tab:

    st.subheader("🤖 AI-Powered Financial Analysis")

    st.caption(
        "Understand your spending behaviour and explore "
        "machine-learning-based expense predictions."
    )

    # --------------------------------------------------
    # SPENDING PATTERN ANALYSIS
    # --------------------------------------------------

    st.markdown("### 🌸 Spending Pattern Analysis")

    try:

        with st.spinner("Analyzing your spending patterns..."):

            pattern_results = get_spending_insights(df)

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Total Expenses Analyzed",
                f"{pattern_results['total_expenses']:,.2f}"
            )

        with col2:
            st.metric(
                "Average Monthly Spending",
                f"{pattern_results['average_monthly_spending']:,.2f}"
            )

        with col3:
            st.metric(
                "Highest Spending Category",
                pattern_results["highest_category"]
            )

        st.divider()

        # Category analysis

        st.markdown("#### 🎨 Spending Distribution by Category")

        category_data = pd.DataFrame({
            "Category": pattern_results["category_totals"].index,
            "Total Spending": pattern_results["category_totals"].values,
            "Percentage (%)": pattern_results["category_percentages"].values
        })

        col_a, col_b = st.columns(2)

        with col_a:

            st.bar_chart(
                pattern_results["category_totals"],
                color="#E9A9C5"
            )

        with col_b:

            st.dataframe(
                category_data,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Total Spending": st.column_config.NumberColumn(
                        format="%,.2f"
                    ),
                    "Percentage (%)": st.column_config.NumberColumn(
                        format="%.2f%%"
                    )
                }
            )

        st.divider()

        # Monthly spending analysis

        st.markdown("#### 📈 Monthly Spending Behaviour")

        st.line_chart(
            pattern_results["monthly_totals"],
            color="#B8A5E3"
        )

        col_a, col_b = st.columns(2)

        with col_a:

            st.metric(
                "Highest Spending Month",
                pattern_results["highest_spending_month"].strftime("%B %Y"),
                f"{pattern_results['highest_month_amount']:,.2f}"
            )

        with col_b:

            spending_change = pattern_results["spending_change_percent"]

            if spending_change is not None:

                st.metric(
                    "Recent Spending Trend",
                    f"{spending_change:+.2f}%",
                    delta_color="inverse"
                )

            else:

                st.metric(
                    "Recent Spending Trend",
                    "Insufficient data"
                )

        # Data quality warning

        if pattern_results["data_quality_issues"] > 0:

            st.warning(
                f"Data quality notice: "
                f"{pattern_results['data_quality_issues']} transactions "
                "have the category 'Salary' but are marked as Expense. "
                "These transactions are flagged for review and have "
                "not been automatically reclassified."
            )

    except Exception as e:

        st.error(f"Spending analysis could not be completed: {e}")

    st.divider()

    # --------------------------------------------------
    # MACHINE LEARNING EXPENSE PREDICTION
    # --------------------------------------------------

    st.markdown("### 🔮 Machine Learning Expense Prediction")

    st.write(
        "SpendWise compares multiple machine learning approaches "
        "and selects a model based on its validation performance."
    )

    try:

        with st.spinner(
            "Evaluating machine learning models. Please wait..."
        ):

            prediction_results = get_prediction_results(df)

        # Forecast period

        last_data_month = pd.Timestamp(
            prediction_results["monthly_data"].index[-1]
        )

        forecast_month = (
            last_data_month + pd.offsets.MonthBegin(1)
        )

        st.markdown("#### 💰 Expense Forecast")

        st.metric(
            f"Predicted Expenses — {forecast_month.strftime('%B %Y')}",
            f"{prediction_results['next_month_prediction']:,.2f}"
        )

        st.caption(
            f"Forecast generated using historical data through "
            f"{last_data_month.strftime('%B %Y')}."
        )

        st.info(
            "This is a historical forecast based on the dataset currently "
            "available. The dataset ends in December 2024, so the displayed "
            "prediction is for January 2025, not a current future-month forecast."
        )

        st.divider()

        # Best model

        st.markdown("#### 🏆 Selected Machine Learning Model")

        st.success(
            f"Best performing model: "
            f"{prediction_results['best_model']}"
        )

        # Model comparison

        st.markdown("#### 📊 Model Performance Comparison")

        st.dataframe(
            prediction_results["model_results"],
            use_container_width=True,
            hide_index=True
        )

        # Evaluation metrics

        st.markdown("#### 🎯 Prediction Evaluation")

        metrics = prediction_results["test_metrics"]

        metric1, metric2 = st.columns(2)

        with metric1:

            st.metric(
                "Mean Absolute Error (MAE)",
                f"{metrics['MAE']:,.2f}"
            )

        with metric2:

            st.metric(
                "Root Mean Squared Error (RMSE)",
                f"{metrics['RMSE']:,.2f}"
            )

        st.caption(
            "Lower MAE and RMSE values generally indicate smaller "
            "prediction errors."
        )

        # Prediction error analysis

        st.markdown("#### 🔍 Prediction Error Analysis")

        st.dataframe(
            prediction_results["error_analysis"],
            use_container_width=True,
            hide_index=True
        )

    except Exception as e:

        st.error(
            f"Expense prediction could not be completed: {e}"
        )

        st.info(
            "Please check that your dataset contains sufficient "
            "historical transactions and that the prediction module "
            "is configured correctly."
        )


# ==================================================
# TRANSACTION HISTORY
# ==================================================

with transactions_tab:

    st.subheader("📋 Transaction History")

    st.caption(
        "Explore, search, filter and download your transactions."
    )

    filter_col1, filter_col2, filter_col3 = st.columns(3)

    with filter_col1:

        search_text = st.text_input(
            "🔎 Search Transactions",
            placeholder="Search descriptions..."
        )

    with filter_col2:

        categories = sorted(
            filtered_df["Category"].dropna().unique().tolist()
        )

        selected_category = st.selectbox(
            "Filter by Category",
            ["All Categories"] + categories
        )

    with filter_col3:

        selected_type = st.selectbox(
            "Filter by Type",
            ["All Types", "Income", "Expense"]
        )


    # Apply filters

    transaction_view = filtered_df.copy()

    if search_text:

        transaction_view = transaction_view[
            transaction_view["Transaction Description"]
            .astype(str)
            .str.contains(
                search_text,
                case=False,
                na=False
            )
        ]

    if selected_category != "All Categories":

        transaction_view = transaction_view[
            transaction_view["Category"] == selected_category
        ]

    if selected_type != "All Types":

        transaction_view = transaction_view[
            transaction_view["Type"] == selected_type
        ]


    st.divider()

    summary_col1, summary_col2 = st.columns(2)

    with summary_col1:

        st.metric(
            "Matching Transactions",
            f"{len(transaction_view):,}"
        )

    with summary_col2:

        st.metric(
            "Filtered Transaction Amount",
            f"{transaction_view['Amount'].sum():,.2f}"
        )


    # Download CSV

    csv_data = transaction_view.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="⬇️ Download Transactions (CSV)",
        data=csv_data,
        file_name="SpendWise_Transactions.csv",
        mime="text/csv"
    )


    # Transaction table

    if not transaction_view.empty:

        display_df = transaction_view.sort_values(
            by="Date",
            ascending=False
        ).copy()

        display_df["Date"] = (
            display_df["Date"].dt.strftime("%Y-%m-%d")
        )

        with st.container(border=True):

            st.dataframe(
                display_df,
                use_container_width=True,
                hide_index=True,
                height=480,
                column_config={

                    "Amount": st.column_config.NumberColumn(
                        "Amount",
                        format="%,.2f"
                    ),

                    "Date": st.column_config.TextColumn(
                        "Date"
                    )

                }
            )

    else:

        st.info(
            "No transactions match your selected filters."
        )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

with st.container(border=True):

    st.markdown("### 💗 SpendWise")

    st.caption("Personal Finance Analytics")

    st.write(
        "Understand your spending. Make smarter financial decisions."
    )
