"""Loading, validation and cleaning of transaction CSV files for SpendWise.

Both the Streamlit app and the training script use these functions, so an
uploaded file and the default dataset go through exactly the same checks.
Every problem a user can cause (missing columns, empty file, unreadable dates)
raises a ValueError with a plain-English message that the app shows instead of
crashing.
"""
import pandas as pd

REQUIRED_COLUMNS = ["Date", "Transaction Description", "Category", "Amount", "Type"]

# Accepted spellings of the Type column, mapped to the two values the app uses.
TYPE_MAPPING = {
    "expense": "Expense", "debit": "Expense", "withdrawal": "Expense",
    "income": "Income", "credit": "Income", "deposit": "Income",
}


def load_and_validate(source, drop_salary_labelled_expenses=True):
    """Read a CSV (path or uploaded file) and return (clean_df, notes).

    `notes` is a list of human-readable messages describing anything that was
    dropped or changed. Raises ValueError if the file cannot be used.
    """
    try:
        raw = pd.read_csv(source)
    except pd.errors.EmptyDataError:
        raise ValueError("The file is empty.") from None
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise ValueError(f"The file could not be read as a CSV ({exc}).") from None
    return clean_transactions(raw, drop_salary_labelled_expenses)


def clean_transactions(raw, drop_salary_labelled_expenses=True):
    """Validate columns and clean values. Returns (clean_df, notes)."""
    df = raw.copy()
    df.columns = df.columns.astype(str).str.strip()
    notes = []

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required column(s): {', '.join(missing)}. "
            f"Columns found in your file: {', '.join(df.columns)}. "
            f"Column names must match exactly: {', '.join(REQUIRED_COLUMNS)}."
        )
    if df.empty:
        raise ValueError("The file has the right columns but no rows.")
    df = df[REQUIRED_COLUMNS].copy()

    # Dates
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    if df["Date"].isna().all():
        raise ValueError("The 'Date' column could not be read as dates (try YYYY-MM-DD).")
    bad = int(df["Date"].isna().sum())
    if bad:
        notes.append(f"{bad} row(s) with an unreadable date were removed.")
        df = df.dropna(subset=["Date"])

    # Amounts (strip currency symbols and thousands separators from text)
    if not pd.api.types.is_numeric_dtype(df["Amount"]):
        df["Amount"] = df["Amount"].astype(str).str.replace(r"[^0-9.\-]", "", regex=True)
    df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")
    bad = int(df["Amount"].isna().sum())
    if bad:
        notes.append(f"{bad} row(s) with a non-numeric amount were removed.")
        df = df.dropna(subset=["Amount"])
    df["Amount"] = df["Amount"].abs()

    # Type: unrecognised values are removed, not silently treated as expenses
    df["Type"] = df["Type"].astype(str).str.strip().str.lower().map(TYPE_MAPPING)
    bad = int(df["Type"].isna().sum())
    if bad:
        notes.append(f"{bad} row(s) with an unrecognised Type were removed "
                     "(use Expense or Income).")
        df = df.dropna(subset=["Type"])

    df["Category"] = df["Category"].fillna("Uncategorised").astype(str).str.strip()
    df["Transaction Description"] = df["Transaction Description"].fillna("").astype(str)

    # Rows labelled Expense but categorised Salary are labelling errors.
    if drop_salary_labelled_expenses:
        mask = (df["Type"] == "Expense") & (df["Category"].str.lower() == "salary")
        if mask.any():
            notes.append(f"{int(mask.sum())} row(s) labelled Expense but categorised "
                         "Salary were excluded as likely labelling errors.")
            df = df[~mask]

    if df.empty or not (df["Type"] == "Expense").any():
        raise ValueError("No expense transactions were found after cleaning the file.")

    return df.sort_values("Date").reset_index(drop=True), notes
