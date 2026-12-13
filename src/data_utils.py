"""Loading, validation and cleaning of transaction CSV files for SpendWise.

Both the Streamlit app and the training script use these functions, so an
uploaded file and the default dataset go through exactly the same checks.

Column handling is deliberately forgiving:
  * header names are matched case-insensitively and through common synonyms
    ("Txn Date", "Details", "Narration", ...);
  * only Date and Amount are mandatory;
  * Type, Category and Description are optional. If Type is missing, negative
    amounts are read as expenses and positive amounts as income; if no amount is
    negative, every row is treated as an expense and a note says so.
The app also lets the user confirm or change the detected mapping, because a
silent wrong guess is worse than asking.

Every problem a user can cause raises a ValueError with a plain-English message
that the app shows instead of crashing.
"""
import re

import pandas as pd

# Canonical column names produced by clean_transactions (used by the whole project).
REQUIRED_COLUMNS = ["Date", "Transaction Description", "Category", "Amount", "Type"]
MANDATORY_COLUMNS = ["Date", "Amount"]
OPTIONAL_COLUMNS = ["Type", "Category", "Transaction Description"]
LOGICAL_PLACEHOLDER = "(not in my file)"  # shown in the app's column-mapping boxes

# Accepted spellings of each column (compared after lower-casing and tidying).
COLUMN_SYNONYMS = {
    "Date": ["date", "transaction date", "txn date", "posting date", "booking date",
             "value date", "timestamp", "day"],
    "Amount": ["amount", "transaction amount", "txn amount", "amt", "value", "sum",
               "total", "price", "cost"],
    "Type": ["type", "transaction type", "txn type", "kind", "direction", "dr cr",
             "debit credit"],
    "Category": ["category", "cat", "expense category", "merchant category",
                 "tag", "group"],
    "Transaction Description": ["transaction description", "description", "details",
                                "narration", "memo", "note", "notes", "merchant",
                                "payee", "particulars", "remarks", "name"],
}

# Accepted spellings of the Type values, mapped to the two values the app uses.
TYPE_MAPPING = {
    "expense": "Expense", "debit": "Expense", "withdrawal": "Expense",
    "dr": "Expense", "spent": "Expense", "out": "Expense",
    "income": "Income", "credit": "Income", "deposit": "Income",
    "cr": "Income", "received": "Income", "in": "Income",
}


def _tidy(name):
    """Lower-case a header and collapse separators so 'Txn_Date ' == 'txn date'."""
    return re.sub(r"[\s_\-/]+", " ", str(name).strip().lower())


def auto_map_columns(columns):
    """Guess which file column plays which role.

    Returns {role: actual_column_name_or_None} for the five roles in
    REQUIRED_COLUMNS. A file column is never assigned to two roles.
    """
    tidy = {col: _tidy(col) for col in columns}
    mapping, used = {}, set()
    for role, synonyms in COLUMN_SYNONYMS.items():
        found = None
        for synonym in synonyms:  # earlier synonyms win
            for col, t in tidy.items():
                if t == synonym and col not in used:
                    found = col
                    break
            if found:
                break
        mapping[role] = found
        if found:
            used.add(found)
    return mapping


def load_and_validate(source, drop_salary_labelled_expenses=True, column_map=None):
    """Read a CSV (path or uploaded file) and return (clean_df, notes).

    `notes` is a list of human-readable messages describing anything that was
    dropped, changed or assumed. Raises ValueError if the file cannot be used.
    """
    try:
        raw = pd.read_csv(source)
    except pd.errors.EmptyDataError:
        raise ValueError("The file is empty.") from None
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise ValueError(f"The file could not be read as a CSV ({exc}).") from None
    return clean_transactions(raw, drop_salary_labelled_expenses, column_map)


def clean_transactions(raw, drop_salary_labelled_expenses=True, column_map=None):
    """Map columns, validate and clean values. Returns (clean_df, notes)."""
    df = raw.copy()
    df.columns = df.columns.astype(str).str.strip()
    notes = []

    mapping = dict(auto_map_columns(df.columns))
    if column_map:  # the user's choices override the guesses
        for role, col in column_map.items():
            mapping[role] = col if col in df.columns else None

    missing = [r for r in MANDATORY_COLUMNS if not mapping.get(r)]
    if missing:
        raise ValueError(
            f"Could not find a column for: {', '.join(missing)}. "
            f"Columns found in your file: {', '.join(df.columns)}. "
            "Pick the right columns in 'Column mapping' in the sidebar "
            "(a date column and a numeric amount column are required)."
        )
    if df.empty:
        raise ValueError("The file has the right columns but no rows.")

    out = pd.DataFrame({
        "Date": df[mapping["Date"]],
        "Amount": df[mapping["Amount"]],
        "Type": df[mapping["Type"]] if mapping.get("Type") else None,
        "Category": df[mapping["Category"]] if mapping.get("Category") else None,
        "Transaction Description": (df[mapping["Transaction Description"]]
                                    if mapping.get("Transaction Description") else None),
    })
    has_type = bool(mapping.get("Type"))
    if not mapping.get("Category"):
        notes.append("No Category column was found; all rows are grouped as 'Uncategorised'.")
    df = out

    # Dates
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    if df["Date"].isna().all():
        raise ValueError("The date column could not be read as dates (try YYYY-MM-DD).")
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
    if df.empty:
        raise ValueError("No usable rows remain: check the date and amount columns.")

    # Type: use the column if present, otherwise infer it from the sign of Amount.
    if has_type:
        df["Type"] = df["Type"].astype(str).str.strip().str.lower().map(TYPE_MAPPING)
        bad = int(df["Type"].isna().sum())
        if bad:
            notes.append(f"{bad} row(s) with an unrecognised Type were removed "
                         "(use Expense or Income).")
            df = df.dropna(subset=["Type"])
    elif (df["Amount"] < 0).any():
        df["Type"] = df["Amount"].apply(lambda a: "Expense" if a < 0 else "Income")
        notes.append("No Type column was found: negative amounts were read as expenses "
                     "and positive amounts as income.")
    else:
        df["Type"] = "Expense"
        notes.append("No Type column was found and no amount is negative, so every row "
                     "was treated as an expense. Add a Type column if your file has income.")
    df["Amount"] = df["Amount"].abs()

    df["Category"] = df["Category"].fillna("Uncategorised").astype(str).str.strip()
    df.loc[df["Category"] == "", "Category"] = "Uncategorised"
    df["Transaction Description"] = df["Transaction Description"].fillna("").astype(str)

    # Rows labelled Expense but categorised Salary are labelling errors.
    if drop_salary_labelled_expenses and has_type:
        mask = (df["Type"] == "Expense") & (df["Category"].str.lower() == "salary")
        if mask.any():
            notes.append(f"{int(mask.sum())} row(s) labelled Expense but categorised "
                         "Salary were excluded as likely labelling errors.")
            df = df[~mask]

    if df.empty or not (df["Type"] == "Expense").any():
        raise ValueError("No expense transactions were found after cleaning the file.")

    df = df[REQUIRED_COLUMNS]
    return df.sort_values("Date").reset_index(drop=True), notes