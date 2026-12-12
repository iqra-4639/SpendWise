
import pandas as pd


def analyze_spending_patterns(df):
    """
    Analyze expense transactions and identify spending patterns.

    Features:
    - Spending by category
    - Monthly spending totals
    - Average monthly spending
    - Highest spending category
    - Category spending percentages
    - Recent spending trend
    - Data-quality flags for suspicious categories
    """

    data = df.copy()

    # 1. Clean and validate data
    required_columns = [
        "Date", "Amount", "Category", "Type"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    data["Date"] = pd.to_datetime(
        data["Date"], errors="coerce"
    )

    data["Amount"] = pd.to_numeric(
        data["Amount"], errors="coerce"
    )

    data["Category"] = data["Category"].astype("string").str.strip()
    data["Type"] = data["Type"].astype("string").str.strip()

    data = data.dropna(
        subset=["Date", "Amount", "Category", "Type"]
    )

    data = data[
        (data["Category"] != "") &
        (data["Type"] != "")
    ].copy()

    if data.empty:
        raise ValueError("No valid transactions found.")

    # 2. Select expense transactions using Type
    expenses = data[
        data["Type"].str.lower() == "expense"
    ].copy()

    if expenses.empty:
        raise ValueError("No expense transactions found.")

    expenses["Amount"] = expenses["Amount"].abs()

    # 3. Flag suspicious category labels
    # Do not automatically change the original category.
    salary_mismatch = (
        expenses["Category"].str.lower() == "salary"
    )

    expenses["Analysis Category"] = expenses["Category"]

    expenses.loc[
        salary_mismatch, "Analysis Category"
    ] = "Needs Review (Salary labelled Expense)"

    data_quality_issues = int(salary_mismatch.sum())

    # 4. Calculate spending by category
    category_totals = (
        expenses.groupby("Analysis Category")["Amount"]
        .sum()
        .sort_values(ascending=False)
    )

    total_expenses = float(expenses["Amount"].sum())

    # 5. Calculate category percentages
    if total_expenses > 0:
        category_percentages = (
            category_totals / total_expenses * 100
        )
    else:
        category_percentages = category_totals.copy()

    # 6. Calculate monthly expenses
    monthly_totals = (
        expenses.set_index("Date")["Amount"]
        .resample("MS")
        .sum()
    )

    average_monthly_spending = float(
        monthly_totals.mean()
    )

    # 7. Identify highest spending category
    highest_category = category_totals.index[0]
    highest_category_amount = float(
        category_totals.iloc[0]
    )

    # 8. Compare latest three months with previous three
    spending_change = None

    if len(monthly_totals) >= 6:
        latest_three = monthly_totals.iloc[-3:].mean()
        previous_three = monthly_totals.iloc[-6:-3].mean()

        if previous_three > 0:
            spending_change = float(
                (
                    (latest_three - previous_three)
                    / previous_three
                ) * 100
            )

    # 9. Find the highest spending month
    highest_spending_month = monthly_totals.idxmax()

    highest_month_amount = float(
        monthly_totals.max()
    )

    # 10. Return analysis results
    return {
        "total_expenses": total_expenses,
        "category_totals": category_totals,
        "category_percentages": category_percentages,
        "monthly_totals": monthly_totals,
        "average_monthly_spending": average_monthly_spending,
        "highest_category": highest_category,
        "highest_category_amount": highest_category_amount,
        "spending_change_percent": spending_change,
        "highest_spending_month": highest_spending_month,
        "highest_month_amount": highest_month_amount,
        "data_quality_issues": data_quality_issues,
        "transactions_analyzed": len(expenses)
    }
