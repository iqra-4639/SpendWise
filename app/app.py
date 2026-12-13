import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Project layout: <root>/app/app.py, <root>/src/*.py, <root>/data/*.csv
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "src"))

from data_utils import REQUIRED_COLUMNS, load_and_validate
from expense_prediction import train_and_evaluate
from spending_patterns import analyze_spending_patterns

DEFAULT_DATA_PATH = ROOT_DIR / "data" / "Personal_Finance_Dataset.csv"
HIGH_UNCERTAINTY_RATIO = 0.25   # warn when typical error > 25% of the forecast
SHORT_HISTORY_MONTHS = 24       # warn when fewer months than this are available
SAMPLE_CSV = (
    "Date,Transaction Description,Category,Amount,Type\n"
    "2024-01-01,Monthly salary,Salary,3500.00,Income\n"
    "2024-01-03,Grocery shopping,Food & Drink,45.20,Expense\n"
    "2024-01-05,Rent payment,Rent,1200.00,Expense\n"
    "2024-01-12,Cinema tickets,Entertainment,24.00,Expense\n"
)

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="SpendWise | Finance Dashboard",
    page_icon="💗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------
# PASTEL THEME
# --------------------------------------------------
st.markdown("""
<style>
.stApp { background-color: #FCF9FD; color: #403B50; }
.block-container { max-width: 1550px; padding: 2rem 2.5rem 3rem 2.5rem; }
h1, h2, h3, h4 { color: #51445F !important; font-weight: 750 !important; }
p, label { color: #898397; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #F2EAFB 0%, #FCEEF4 55%, #EAF6F0 100%); border-right: 1px solid #E9DFEF; }
[data-testid="stSidebar"] > div { padding: 1.5rem 1.1rem; }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { color: #695581 !important; }
[data-testid="stSidebar"] [data-testid="stMetric"] { background: rgba(255,255,255,0.75); border: 1px solid #E8DDF0; border-radius: 13px; padding: 12px; }
.brand { color: #8067B1; font-size: 28px; font-weight: 850; }
.brand-caption { color: #93869F; font-size: 12px; }
div[data-testid="stVerticalBlockBorderWrapper"] { background-color: #FFFFFF; border: 1px solid #EEE5F0; border-radius: 16px; box-shadow: 0 4px 15px rgba(91, 69, 111, 0.045); transition: all 0.2s ease; }
div[data-testid="stVerticalBlockBorderWrapper"]:hover { border-color: #D9C8E9; box-shadow: 0 7px 20px rgba(91, 69, 111, 0.08); }
[data-testid="stMetric"] { padding: 7px 5px; }
[data-testid="stMetricLabel"] { color: #898397 !important; font-size: 13px !important; font-weight: 650 !important; }
[data-testid="stMetricValue"] { color: #51445F !important; font-size: clamp(19px, 2vw, 27px) !important; font-weight: 800 !important; overflow-wrap: anywhere; }
.stButton > button, .stDownloadButton > button { background: #F0E9F9; color: #755D98; border: 1px solid #E0D4ED; border-radius: 11px; font-weight: 700; min-height: 40px; transition: all 0.2s ease; }
.stButton > button:hover, .stDownloadButton > button:hover { background: #E6DAF5; border-color: #C6B1E2; color: #634A8C; transform: translateY(-2px); }
.stTextInput input, .stDateInput input, .stSelectbox div[data-baseweb="select"] { border-radius: 10px; border-color: #E7DFEB; }
.stTabs [data-baseweb="tab-list"] { gap: 10px; border-bottom: 1px solid #EEE7F1; }
.stTabs [data-baseweb="tab"] { padding: 12px 16px; color: #91879C; font-weight: 700; }
.stTabs [aria-selected="true"] { color: #8067B1 !important; border-bottom: 3px solid #B8A5E3; }
[data-testid="stDataFrame"] { border: 1px solid #EEE5F0; border-radius: 13px; overflow: hidden; }
hr { border-color: #EEE7F1 !important; }
@media (max-width: 768px) { .block-container { padding: 1rem 1rem 2rem 1rem; } [data-testid="stMetricValue"] { font-size: 19px !important; } .stTabs [data-baseweb="tab"] { padding: 10px 8px; font-size: 12px; } }
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# SIDEBAR - FILE UPLOAD
# --------------------------------------------------
with st.sidebar:
    st.markdown('<div class="brand">💗 SpendWise</div>', unsafe_allow_html=True)
    st.markdown('<div class="brand-caption">Personal Finance Analytics</div>', unsafe_allow_html=True)
    st.divider()

    st.subheader("📁 Upload Your Data")
    uploaded_file = st.file_uploader("Upload a transaction CSV", type=["csv"])
    with st.expander("Required CSV format"):
        st.write("Your file needs these columns, spelled exactly:")
        st.code(", ".join(REQUIRED_COLUMNS), language=None)
        st.write("Type must be Expense or Income. About 18 months of history or more is needed for predictions.")
        st.download_button("⬇️ Download sample CSV", SAMPLE_CSV.encode("utf-8"),
                           file_name="SpendWise_sample.csv", mime="text/csv")
    st.divider()


# --------------------------------------------------
# LOAD DATASET (default or uploaded; same validation for both)
# --------------------------------------------------
@st.cache_data
def load_default_data():
    return load_and_validate(DEFAULT_DATA_PATH)


load_notes = []
if uploaded_file is not None:
    try:
        df, load_notes = load_and_validate(uploaded_file)
        st.success(f"Loaded {len(df):,} transactions from {uploaded_file.name}.")
    except ValueError as exc:
        st.error(f"❌ {exc}")
        st.info("Fix the file and upload it again, or remove it to use the default dataset.")
        st.stop()
    except Exception as exc:  # anything unexpected must not crash the app
        st.error(f"❌ Something went wrong while reading the file: {exc}")
        st.stop()
    data_id = f"{uploaded_file.name}-{uploaded_file.size}"
else:
    try:
        df, load_notes = load_default_data()
    except FileNotFoundError:
        st.error(f"Default dataset not found at {DEFAULT_DATA_PATH}. Upload your own CSV in the sidebar.")
        st.stop()
    except ValueError as exc:
        st.error(f"❌ The default dataset could not be used: {exc}")
        st.stop()
    st.info("Using the default synthetic dataset. Upload your own CSV in the sidebar.")
    data_id = "default"

if load_notes:
    with st.expander(f"Data checks: {len(load_notes)} note(s)"):
        for note in load_notes:
            st.warning(note)


# --------------------------------------------------
# CACHED ANALYSIS FUNCTIONS
# --------------------------------------------------
@st.cache_data(show_spinner=False)
def get_spending_insights(data):
    return analyze_spending_patterns(data)


@st.cache_data(show_spinner=False)
def get_prediction_results(data):
    return train_and_evaluate(data)


# --------------------------------------------------
# SIDEBAR FILTERS (the key depends on the dataset, so a new upload never reuses old bounds)
# --------------------------------------------------
min_date = df["Date"].min().date()
max_date = df["Date"].max().date()
filter_key = f"date_filter_{data_id}"

with st.sidebar:
    st.subheader("Dashboard Filters")
    if filter_key not in st.session_state:
        st.session_state[filter_key] = (min_date, max_date)

    if st.button("↺ Reset All Filters", use_container_width=True):
        st.session_state[filter_key] = (min_date, max_date)
        st.rerun()

    date_range = st.date_input("Select Date Range", min_value=min_date,
                               max_value=max_date, key=filter_key)
    st.caption("The date range applies to the Overview and Transactions tabs. "
               "Predictions always use your full history.")
    st.divider()
    st.metric("Total Transactions", f"{len(df):,}")
    st.divider()
    st.caption("💗 SpendWise v1.0")

# --------------------------------------------------
# DATE FILTERING
# --------------------------------------------------
if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    start_date, end_date = date_range
    filtered_df = df[(df["Date"].dt.date >= start_date) & (df["Date"].dt.date <= end_date)].copy()
else:
    filtered_df = df.copy()

# --------------------------------------------------
# FINANCIAL CALCULATIONS
# --------------------------------------------------
expenses = filtered_df[filtered_df["Type"] == "Expense"]
income = filtered_df[filtered_df["Type"] == "Income"]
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
    st.write("Your money, your goals, your peace of mind. Explore your spending patterns, "
             "monitor your income, and make smarter financial decisions.")

overview_tab, ai_tab, transactions_tab = st.tabs(
    ["🌷 Financial Overview", "🤖 AI Insights & Predictions", "📋 Transactions"])

# ==================================================
# FINANCIAL OVERVIEW
# ==================================================
with overview_tab:
    st.subheader("Your Financial Snapshot")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        with st.container(border=True):
            st.markdown("💸")
            st.metric("Total Expenses", f"{total_expenses:,.2f}")
    with col2:
        with st.container(border=True):
            st.markdown("💰")
            st.metric("Total Income", f"{total_income:,.2f}")
    with col3:
        with st.container(border=True):
            st.markdown("🌸")
            st.metric("Net Balance", f"{balance:,.2f}",
                      delta="Surplus" if balance >= 0 else "Deficit",
                      delta_color="normal" if balance >= 0 else "inverse")
    with col4:
        with st.container(border=True):
            st.markdown("🧾")
            st.metric("Transactions", f"{transaction_count:,}")

    st.divider()
    st.subheader("🎨 Category-wise Expense Analysis")
    if not expenses.empty:
        category_expenses = expenses.groupby("Category")["Amount"].sum().sort_values(ascending=False)
        st.bar_chart(category_expenses, x_label="Category", y_label="Total Expenses", color="#E9A9C5")
    else:
        st.info("No category data available.")

    st.divider()
    st.subheader("⚖️ Income vs Expenses")
    comparison = pd.DataFrame({"Amount": [total_income, total_expenses]}, index=["Income", "Expenses"])
    st.bar_chart(comparison, y="Amount", color="#9ACDBB")

# ==================================================
# AI INSIGHTS AND EXPENSE PREDICTION
# ==================================================
with ai_tab:
    st.subheader("🤖 AI-Powered Financial Analysis")
    st.caption("⚠️ SpendWise is for analysis and learning, not financial advice. "
               "Forecasts are estimates and can be wrong.")

    # 1. Spending pattern analysis (selected date range)
    st.markdown("### 🌸 Spending Pattern Analysis")
    try:
        pattern_results = get_spending_insights(filtered_df)
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Expenses Analyzed", f"{pattern_results['total_expenses']:,.2f}")
        c2.metric("Average Monthly Spending", f"{pattern_results['average_monthly_spending']:,.2f}")
        c3.metric("Highest Spending Category", pattern_results["highest_category"])
    except ValueError as exc:
        st.info(f"Spending patterns are not available for this date range: {exc}")

    st.divider()

    # 2. Machine-learning prediction (full history)
    st.markdown("### 🔮 Machine Learning Expense Prediction")
    prediction_results = None
    try:
        with st.spinner("Evaluating machine learning models. Please wait..."):
            prediction_results = get_prediction_results(df)
    except ValueError as exc:
        st.error(f"Prediction could not be completed: {exc}")
        st.info("Upload a file with more monthly expense history to enable predictions.")
    except Exception as exc:
        st.error(f"Unexpected problem while training the models: {exc}")

    if prediction_results is not None:
        r = prediction_results
        pred, typical_error = r["next_month_prediction"], r["typical_error"]
        forecast_month = r["forecast_month"]

        st.markdown("#### 💰 Expense Forecast")
        m1, m2, m3 = st.columns(3)
        m1.metric(f"Predicted Expenses — {forecast_month.strftime('%B %Y')}", f"{pred:,.2f}")
        m2.metric("Typical error (± held-out MAE)", f"{typical_error:,.2f}")
        m3.metric("Selected model", r["best_model"])
        st.caption(f"Training and evaluation took {r['elapsed_seconds']:.2f} s on "
                   f"{r['n_months']} months of history.")

        # When is the model unsure? Say so instead of hiding it.
        if not r["beats_baseline"]:
            st.warning("The selected model did not beat the simple baselines on validation "
                       "data, so treat this forecast with extra caution.")
        if r["n_months"] < SHORT_HISTORY_MONTHS:
            st.warning(f"Only {r['n_months']} months of history are available; "
                       "forecasts get more reliable with more data.")
        if pred > 0 and typical_error / pred > HIGH_UNCERTAINTY_RATIO:
            st.warning("Your monthly spending varies a lot, so the typical error is large "
                       "compared with the forecast.")

        history = r["monthly_series"].rename("Actual monthly expenses")
        forecast_line = pd.Series([history.iloc[-1], pred],
                                  index=[history.index[-1], forecast_month], name="Forecast")
        st.line_chart(pd.concat([history, forecast_line], axis=1))

        # 3. Budget comparison
        st.markdown("#### 🎯 Compare Prediction with Your Budget")
        col_b1, col_b2 = st.columns(2)
        with col_b1:
            user_budget = st.number_input("Enter your planned budget for next month:",
                                          min_value=0.0, value=0.0, step=100.0)
        with col_b2:
            if user_budget > 0:
                difference = pred - user_budget
                if difference > 0:
                    st.error(f"⚠️ Predicted expenses exceed your budget by {difference:,.2f}")
                else:
                    st.success(f"✅ You are projected to be {abs(difference):,.2f} under budget!")
                if abs(difference) <= typical_error:
                    st.caption("This is within the typical forecast error, so it is a close call.")
            else:
                st.caption("Enter a budget above 0 to see whether you are likely to be over or under.")

        # 4. What-if simulator
        st.markdown("#### 🧮 What-if: Cut Spending in a Category")
        recent = df[(df["Type"] == "Expense") &
                    (df["Date"] >= df["Date"].max() - pd.DateOffset(months=12))]
        share = recent.groupby("Category")["Amount"].sum()
        share = (share / share.sum()).sort_values(ascending=False)
        w1, w2, w3 = st.columns(3)
        with w1:
            category = st.selectbox("Category", list(share.index))
        with w2:
            cut = st.slider("Reduce spending in this category by (%)", 0, 100, 10)
        adjusted = pred * (1 - share[category] * cut / 100)
        with w3:
            st.metric("Adjusted forecast", f"{adjusted:,.2f}",
                      delta=f"{adjusted - pred:,.2f}", delta_color="inverse")
        st.caption(f"Simple estimate: {category} made up {share[category]:.1%} of your spending in "
                   "the last 12 months, and that share is assumed to stay the same.")

        st.divider()

        # 5. Model comparison: training vs validation
        st.markdown("#### 📊 Model Comparison: Training vs Validation")
        st.caption(f"Chronological split. Train: {r['split_info']['train']}. "
                   f"Validation: {r['split_info']['validation']}. Test: {r['split_info']['test']}. "
                   "A large gap between validation and training MAE suggests overfitting.")
        st.dataframe(
            r["model_results"].style.format({
                "Training MAE": "{:.2f}", "Validation MAE": "{:.2f}",
                "Validation MAPE (%)": "{:.2f}%", "Gap (Val - Train MAE)": "{:+.2f}"}),
            use_container_width=True, hide_index=True)
        st.caption("The selected model is the ML model with the lowest validation MAE. "
                   + (f"Its settings were tuned on the validation set: {r['best_params']}."
                      if r["best_params"] else ""))

        # 6. Final test evaluation (all methods)
        st.markdown("#### 🎯 Final Test Set Evaluation (all methods)")
        st.dataframe(
            r["test_results"].style.format({
                "MAE": "{:.2f}", "RMSE": "{:.2f}", "R²": "{:.3f}",
                "MAPE (%)": "{:.2f}%", "Budget Call Accuracy (%)": "{:.0f}%"}),
            use_container_width=True, hide_index=True)
        st.caption("Budget Call Accuracy: how often the forecast correctly says over or under a "
                   "budget, where the budget is simulated as the previous 3 months' average.")
        t = r["test_metrics"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric(f"MAE ({r['best_model']})", f"{t['MAE']:,.2f}")
        k2.metric("RMSE", f"{t['RMSE']:,.2f}")
        k3.metric("R²", f"{t['R2']:.3f}")
        k4.metric("MAPE", f"{t['MAPE']:.2f}%")

        # 7. Error analysis
        st.markdown("#### 🔍 Prediction Error Analysis")
        st.line_chart(r["error_analysis"].set_index("Month")[["Actual Expenses", "Predicted Expenses"]])
        st.dataframe(
            r["error_analysis"].style.format({
                "Actual Expenses": "{:,.2f}", "Predicted Expenses": "{:,.2f}",
                "Signed Error (Pred - Actual)": "{:+,.2f}", "Absolute Error": "{:,.2f}",
                "Error (%)": "{:.1f}%"}),
            use_container_width=True, hide_index=True)

# ==================================================
# TRANSACTION HISTORY
# ==================================================
with transactions_tab:
    st.subheader("📋 Transaction History")
    filter_col1, filter_col2, filter_col3 = st.columns(3)

    with filter_col1:
        search_text = st.text_input("🔎 Search Transactions", placeholder="Search descriptions...")
    with filter_col2:
        categories = sorted(filtered_df["Category"].dropna().unique().tolist())
        selected_category = st.selectbox("Filter by Category", ["All Categories"] + categories)
    with filter_col3:
        selected_type = st.selectbox("Filter by Type", ["All Types", "Income", "Expense"])

    transaction_view = filtered_df.copy()
    if search_text:
        transaction_view = transaction_view[
            transaction_view["Transaction Description"].astype(str)
            .str.contains(search_text, case=False, na=False, regex=False)]
    if selected_category != "All Categories":
        transaction_view = transaction_view[transaction_view["Category"] == selected_category]
    if selected_type != "All Types":
        transaction_view = transaction_view[transaction_view["Type"] == selected_type]

    st.divider()
    s1, s2 = st.columns(2)
    s1.metric("Matching Transactions", f"{len(transaction_view):,}")
    s2.metric("Filtered Transaction Amount", f"{transaction_view['Amount'].sum():,.2f}")

    csv_data = transaction_view.to_csv(index=False).encode("utf-8")
    st.download_button(label="⬇️ Download Transactions (CSV)", data=csv_data,
                       file_name="SpendWise_Transactions.csv", mime="text/csv")

    if not transaction_view.empty:
        display_df = transaction_view.sort_values(by="Date", ascending=False).copy()
        display_df["Date"] = display_df["Date"].dt.strftime("%Y-%m-%d")
        with st.container(border=True):
            st.dataframe(display_df, use_container_width=True, hide_index=True, height=480)
    else:
        st.info("No transactions match your selected filters.")

# --------------------------------------------------
# FOOTER
# --------------------------------------------------
st.divider()
with st.container(border=True):
    st.markdown("### 💗 SpendWise")
    st.caption("Personal Finance Analytics")
    st.write("Understand your spending. Make smarter financial decisions.")