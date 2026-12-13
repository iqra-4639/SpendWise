"""Run from the project root:  python -m pytest tests -q"""
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from data_utils import REQUIRED_COLUMNS, auto_map_columns, load_and_validate  # noqa: E402
from expense_prediction import (FEATURE_COLUMNS, load_saved_results, make_cv_folds,  # noqa: E402
                                monthly_expense_totals, save_results, train_and_evaluate)

CSV_COLUMNS = ["Date", "Transaction Description", "Category", "Amount", "Type"]


def make_csv(months=60, extra_rows=None, drop_col=None):
    rng = np.random.default_rng(0)
    rows = []
    for i, month in enumerate(pd.date_range("2020-01-01", periods=months, freq="MS")):
        rows.append([month, "Salary", "Salary", 3000, "Income"])
        rows.append([month, "Rent", "Rent", 1000 + i, "Expense"])
        for _ in range(8):
            rows.append([month + pd.Timedelta(days=int(rng.integers(1, 27))), "Shop", "Food",
                         float(rng.uniform(10, 60)), "Expense"])
    df = pd.DataFrame(rows, columns=CSV_COLUMNS)
    if extra_rows:
        df = pd.concat([df, pd.DataFrame(extra_rows, columns=CSV_COLUMNS)])
    if drop_col:
        df = df.drop(columns=drop_col)
    return io.StringIO(df.to_csv(index=False))


# ------------------------------------------------------------ data loading
def test_valid_file_loads():
    df, notes = load_and_validate(make_csv())
    assert list(df.columns) == REQUIRED_COLUMNS and notes == []


def test_missing_amount_column_message_names_it():
    with pytest.raises(ValueError, match="Amount"):
        load_and_validate(make_csv(drop_col="Amount"))


def test_missing_optional_category_is_allowed_with_note():
    df, notes = load_and_validate(make_csv(drop_col="Category"))
    assert (df["Category"] == "Uncategorised").all()
    assert any("Category" in n for n in notes)


def test_headers_are_matched_loosely():
    text = ("txn_date,DETAILS,Amt,Kind\n2024-01-01,Pay,3000,income\n"
            "2024-01-02,Shop,40,debit\n")
    df, notes = load_and_validate(io.StringIO(text))
    assert list(df.columns) == REQUIRED_COLUMNS
    assert set(df["Type"]) == {"Income", "Expense"}
    assert auto_map_columns(["txn_date", "DETAILS", "Amt", "Kind"])["Date"] == "txn_date"


def test_signed_amounts_without_type_column():
    text = "Date,Amount\n2024-01-01,3000\n2024-01-02,-40\n"
    df, notes = load_and_validate(io.StringIO(text))
    assert df.loc[df["Amount"] == 40, "Type"].iloc[0] == "Expense"
    assert any("negative amounts" in n for n in notes)


def test_all_positive_without_type_is_all_expenses_with_note():
    df, notes = load_and_validate(io.StringIO("Date,Amount\n2024-01-01,30\n2024-01-02,40\n"))
    assert set(df["Type"]) == {"Expense"} and any("every row" in n for n in notes)


def test_user_column_map_overrides_guess():
    text = "when,how much\n2024-01-01,30\n2024-01-02,40\n"
    df, _ = load_and_validate(io.StringIO(text),
                              column_map={"Date": "when", "Amount": "how much"})
    assert len(df) == 2


def test_empty_file():
    with pytest.raises(ValueError, match="empty"):
        load_and_validate(io.StringIO(""))


def test_bad_dates():
    bad = io.StringIO("Date,Transaction Description,Category,Amount,Type\nx,a,b,1,Expense\n")
    with pytest.raises(ValueError, match="date"):
        load_and_validate(bad)


def test_salary_labelled_expense_is_excluded_with_note():
    extra = [[pd.Timestamp("2021-05-01"), "Pay", "Salary", 5000, "Expense"]]
    df, notes = load_and_validate(make_csv(extra_rows=extra))
    assert any("Salary" in n for n in notes)
    assert not ((df["Type"] == "Expense") & (df["Category"] == "Salary")).any()


def test_unrecognised_type_is_dropped_not_expense():
    extra = [[pd.Timestamp("2021-05-02"), "x", "Misc", 10, "Transfer"]]
    df, notes = load_and_validate(make_csv(extra_rows=extra))
    assert any("Type" in n for n in notes) and "Transfer" not in df["Type"].values


# ---------------------------------------------------------------- pipeline
def test_pipeline_outputs_and_chronology():
    df, _ = load_and_validate(make_csv())
    r = train_and_evaluate(df)
    assert set(r["test_results"]["Model"]) == {
        "Last Month Baseline", "Training Average Baseline",
        "Multiple Linear Regression", "Decision Tree Regression"}
    assert len(r["error_analysis"]) >= 10
    assert "Likely Cause" in r["error_analysis"].columns
    assert r["next_month_prediction"] > 0
    assert not r["model_results"].isna().any().any()
    dev_end = r["split_info"]["development"].split(" to ")[1][:7]
    assert r["error_analysis"]["Month"].iloc[0] > dev_end  # test months follow development


def test_cv_folds_are_chronological_and_expanding():
    folds = make_cv_folds(43)
    assert len(folds) == 5
    for (tr, va) in folds:
        assert tr.max() < va.min()                     # validation is always after training
    assert all(len(folds[i][0]) < len(folds[i + 1][0]) for i in range(len(folds) - 1))
    assert folds[-1][1].max() == 42                    # last fold ends at the last dev month
    assert len(make_cv_folds(9)) >= 2                  # smallest allowed history still works


def test_features_use_only_past_months():
    df, _ = load_and_validate(make_csv())
    r = train_and_evaluate(df)
    series = r["monthly_series"]
    row = r["monthly_data"].iloc[10]
    t = series.index.get_loc(r["monthly_data"].index[10])
    assert row["lag_1"] == pytest.approx(series.iloc[t - 1])
    assert row["rolling_mean_3"] == pytest.approx(series.iloc[t - 3:t].mean())
    assert set(FEATURE_COLUMNS) <= set(r["monthly_data"].columns)


def test_saved_results_load_only_for_same_data(tmp_path):
    df, _ = load_and_validate(make_csv())
    r = train_and_evaluate(df)
    path = tmp_path / "res.joblib"
    save_results(r, path)
    assert load_saved_results(path, monthly_expense_totals(df)) is not None
    other, _ = load_and_validate(make_csv(months=40))
    assert load_saved_results(path, monthly_expense_totals(other)) is None
    assert load_saved_results(tmp_path / "missing.joblib", monthly_expense_totals(df)) is None


def test_too_little_history_gives_clear_error():
    df, _ = load_and_validate(make_csv(months=10))
    with pytest.raises(ValueError, match="usable months"):
        train_and_evaluate(df)