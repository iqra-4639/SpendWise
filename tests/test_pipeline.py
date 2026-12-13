"""Run from the project root:  python -m pytest tests -q"""
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from data_utils import REQUIRED_COLUMNS, load_and_validate  # noqa: E402
from expense_prediction import FEATURE_COLUMNS, train_and_evaluate  # noqa: E402


def make_csv(months=60, extra_rows=None, drop_col=None):
    rng = np.random.default_rng(0)
    rows = []
    for i, month in enumerate(pd.date_range("2020-01-01", periods=months, freq="MS")):
        rows.append([month, "Salary", "Salary", 3000, "Income"])
        rows.append([month, "Rent", "Rent", 1000 + i, "Expense"])
        for _ in range(8):
            rows.append([month + pd.Timedelta(days=int(rng.integers(1, 27))), "Shop", "Food",
                         float(rng.uniform(10, 60)), "Expense"])
    df = pd.DataFrame(rows, columns=REQUIRED_COLUMNS)
    if extra_rows:
        df = pd.concat([df, pd.DataFrame(extra_rows, columns=REQUIRED_COLUMNS)])
    if drop_col:
        df = df.drop(columns=drop_col)
    return io.StringIO(df.to_csv(index=False))


def test_valid_file_loads():
    df, notes = load_and_validate(make_csv())
    assert list(df.columns) == REQUIRED_COLUMNS and notes == []


def test_missing_column_message_names_it():
    with pytest.raises(ValueError, match="Category"):
        load_and_validate(make_csv(drop_col="Category"))


def test_empty_file():
    with pytest.raises(ValueError, match="empty"):
        load_and_validate(io.StringIO(""))


def test_bad_dates():
    bad = io.StringIO("Date,Transaction Description,Category,Amount,Type\nx,a,b,1,Expense\n")
    with pytest.raises(ValueError, match="Date"):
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


def test_pipeline_outputs_and_chronology():
    df, _ = load_and_validate(make_csv())
    r = train_and_evaluate(df)
    assert set(r["test_results"]["Model"]) == {
        "Last Month Baseline", "Training Average Baseline",
        "Multiple Linear Regression", "Decision Tree Regression", "Random Forest Regression"}
    assert len(r["error_analysis"]) >= 10
    assert r["next_month_prediction"] > 0
    assert not r["model_results"].isna().any().any()
    months = r["monthly_data"].index
    assert months.is_monotonic_increasing
    val_end = r["split_info"]["validation"].split(" to ")[1][:7]
    assert r["error_analysis"]["Month"].iloc[0] > val_end  # test months come after validation


def test_features_use_only_past_months():
    df, _ = load_and_validate(make_csv())
    r = train_and_evaluate(df)
    series = r["monthly_series"]
    row = r["monthly_data"].iloc[10]
    t = series.index.get_loc(r["monthly_data"].index[10])
    assert row["lag_1"] == pytest.approx(series.iloc[t - 1])
    assert row["rolling_mean_3"] == pytest.approx(series.iloc[t - 3:t].mean())
    assert set(FEATURE_COLUMNS) <= set(r["monthly_data"].columns)


def test_too_little_history_gives_clear_error():
    df, _ = load_and_validate(make_csv(months=10))
    with pytest.raises(ValueError, match="usable months"):
        train_and_evaluate(df)