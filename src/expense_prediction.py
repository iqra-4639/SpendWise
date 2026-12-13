"""Monthly expense forecasting for SpendWise.

Pipeline: transactions -> monthly expense totals -> lag / rolling / seasonal
features -> chronological train / validation / test split -> three regression
models (plus two baselines) -> evaluation -> forecast for next month.

Leakage control (SOP-8.1, 8.2):
  * Every feature for month t uses only months before t (shift(1) before rolling).
  * The split is chronological: train < validation < test.
  * The scaler lives inside the pipeline, so it is fitted on training rows only.
  * Model choice and tree tuning use the validation set only.
  * The test set is scored once per method, for the final report.
"""
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

RANDOM_SEED = 42
TEST_FRACTION = 0.20
VALIDATION_FRACTION = 0.15
MIN_USABLE_MONTHS = 12
HISTORY_MONTHS_NEEDED = 6  # longest look-back used by a feature (rolling_mean_6)

FEATURE_COLUMNS = [
    "time_index", "lag_1", "lag_2", "lag_3",
    "rolling_mean_3", "rolling_mean_6", "month_sin", "month_cos",
]

LR_NAME = "Multiple Linear Regression"
DT_NAME = "Decision Tree Regression"
RF_NAME = "Random Forest Regression"
BASE_LAST = "Last Month Baseline"
BASE_MEAN = "Training Average Baseline"

# Small grids searched on the validation set only.
TREE_GRID = [{"max_depth": d, "min_samples_leaf": leaf}
             for d in (2, 3, 4, 5, 6) for leaf in (1, 2, 3, 4)]
RF_TREES = 200
RF_GRID = [{"max_depth": d, "min_samples_leaf": leaf}
           for d in (2, 3, 4, 5) for leaf in (2, 3, 4)]


# ---------------------------------------------------------------- data prep
def monthly_expense_totals(df):
    """Sum expense transactions per calendar month (month-start index)."""
    data = df.copy()
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    data["Amount"] = pd.to_numeric(data["Amount"], errors="coerce")
    data = data.dropna(subset=["Date", "Amount"])
    expenses = data[data["Type"].astype(str).str.strip().str.lower() == "expense"]
    if expenses.empty:
        raise ValueError("No expense transactions were found.")
    amounts = expenses.assign(Amount=expenses["Amount"].abs())
    return amounts.set_index("Date")["Amount"].resample("MS").sum()


def build_feature_table(monthly):
    """Features for every month, using only earlier months. Last column: target."""
    features = pd.DataFrame(index=monthly.index)
    features["time_index"] = np.arange(len(monthly))
    for k in (1, 2, 3):
        features[f"lag_{k}"] = monthly.shift(k)
    features["rolling_mean_3"] = monthly.shift(1).rolling(3).mean()
    features["rolling_mean_6"] = monthly.shift(1).rolling(6).mean()
    month_number = monthly.index.month
    features["month_sin"] = np.sin(2 * np.pi * month_number / 12)
    features["month_cos"] = np.cos(2 * np.pi * month_number / 12)
    features["target"] = monthly
    return features


def prepare_monthly_data(df):
    """Rows that have a full set of features (the first months are dropped)."""
    return build_feature_table(monthly_expense_totals(df)).dropna()


# ------------------------------------------------------------------ metrics
def calculate_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    safe = np.where(actual == 0, 0.01, actual)
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": float(r2_score(actual, predicted)),
        "MAPE": float(np.mean(np.abs((actual - predicted) / safe)) * 100),
    }


def budget_call_accuracy(actual, predicted, budget):
    """% of months where 'over budget?' from the forecast matches reality."""
    actual, predicted, budget = (np.asarray(a, dtype=float) for a in (actual, predicted, budget))
    return float(np.mean((actual > budget) == (predicted > budget)) * 100)


def _clip(values):
    return np.maximum(np.asarray(values, dtype=float), 0)


# ------------------------------------------------------------------- models
def build_model(name, params=None):
    """Return a fresh, unfitted model."""
    if name == LR_NAME:
        return make_pipeline(StandardScaler(), LinearRegression())
    if name == DT_NAME:
        params = params or {"max_depth": 4, "min_samples_leaf": 2}
        return DecisionTreeRegressor(random_state=RANDOM_SEED, **params)
    if name == RF_NAME:
        params = params or {"max_depth": 3, "min_samples_leaf": 3}
        return RandomForestRegressor(n_estimators=RF_TREES, max_features="sqrt",
                                     random_state=RANDOM_SEED, n_jobs=1, **params)
    raise ValueError(f"Unknown model: {name}")


def tune_model(name, grid, X_train, y_train, X_val, y_val):
    """Pick settings with the lowest validation MAE (training data only for fitting)."""
    best_params, best_mae = None, np.inf
    for params in grid:
        model = build_model(name, params).fit(X_train, y_train)
        mae = mean_absolute_error(y_val, _clip(model.predict(X_val)))
        if mae < best_mae:  # strict '<' keeps the simplest tree on ties
            best_params, best_mae = params, mae
    return best_params


def predict_next_month(monthly, model):
    """Forecast the month after the last one in `monthly` with a fitted model."""
    next_month = monthly.index[-1] + pd.offsets.MonthBegin(1)
    extended = pd.concat([monthly, pd.Series([np.nan], index=[next_month])])
    row = build_feature_table(extended).iloc[[-1]][FEATURE_COLUMNS]
    if row.isna().any().any():
        raise ValueError("Not enough history to build features for next month.")
    return float(max(0.0, model.predict(row)[0]))


# --------------------------------------------------------------- evaluation
def _validation_row(name, kind, y_train, p_train, y_val, p_val):
    train = calculate_metrics(y_train, p_train)
    val = calculate_metrics(y_val, p_val)
    return {
        "Model": name, "Type": kind,
        "Training MAE": train["MAE"], "Validation MAE": val["MAE"],
        "Validation MAPE (%)": val["MAPE"],
        "Gap (Val - Train MAE)": val["MAE"] - train["MAE"],
    }


def train_and_evaluate(df):
    """Train, validate and test all methods; return everything the app needs."""
    started = time.perf_counter()
    monthly = monthly_expense_totals(df)
    data = build_feature_table(monthly).dropna()
    n = len(data)
    if n < MIN_USABLE_MONTHS:
        raise ValueError(
            f"Only {n} usable months of history were found; at least {MIN_USABLE_MONTHS} "
            f"are needed (the first {HISTORY_MONTHS_NEEDED} months are used to build "
            f"features, so about {MIN_USABLE_MONTHS + HISTORY_MONTHS_NEEDED} months of "
            "data are required)."
        )

    test_size = max(3, int(np.ceil(n * TEST_FRACTION)))
    val_size = max(2, int(np.ceil(n * VALIDATION_FRACTION)))
    train_size = n - val_size - test_size
    if train_size < 6:
        raise ValueError("Not enough observations for the train/validation/test split.")

    X, y = data[FEATURE_COLUMNS], data["target"]
    X_train, y_train = X.iloc[:train_size], y.iloc[:train_size]
    X_val, y_val = X.iloc[train_size:train_size + val_size], y.iloc[train_size:train_size + val_size]
    X_test, y_test = X.iloc[train_size + val_size:], y.iloc[train_size + val_size:]

    model_params = {
        LR_NAME: None,
        DT_NAME: tune_model(DT_NAME, TREE_GRID, X_train, y_train, X_val, y_val),
        RF_NAME: tune_model(RF_NAME, RF_GRID, X_train, y_train, X_val, y_val),
    }

    # ---- training vs validation (overfitting analysis, model selection)
    train_mean = float(y_train.mean())
    rows = []
    for name, p_tr, p_va in [
        (BASE_LAST, X_train["lag_1"], X_val["lag_1"]),
        (BASE_MEAN, np.full(len(y_train), train_mean), np.full(len(y_val), train_mean)),
    ]:
        rows.append(_validation_row(name, "Baseline", y_train, p_tr, y_val, p_va))
    for name, params in model_params.items():
        model = build_model(name, params).fit(X_train, y_train)
        rows.append(_validation_row(name, "ML model", y_train, _clip(model.predict(X_train)),
                                    y_val, _clip(model.predict(X_val))))
    results_df = pd.DataFrame(rows).sort_values("Validation MAE").reset_index(drop=True)

    ml_rows = results_df[results_df["Type"] == "ML model"]
    best_name = ml_rows.iloc[0]["Model"]  # lowest validation MAE among ML models
    best_baseline_mae = results_df[results_df["Type"] == "Baseline"]["Validation MAE"].min()
    beats_baseline = bool(ml_rows.iloc[0]["Validation MAE"] < best_baseline_mae)

    # ---- final test: refit on train + validation, score each method once
    X_tv, y_tv = pd.concat([X_train, X_val]), pd.concat([y_train, y_val])
    test_preds = {
        BASE_LAST: X_test["lag_1"].to_numpy(),
        BASE_MEAN: np.full(len(y_test), float(y_tv.mean())),
    }
    for name, params in model_params.items():
        fitted = build_model(name, params).fit(X_tv, y_tv)
        test_preds[name] = _clip(fitted.predict(X_test))

    simulated_budget = X_test["rolling_mean_3"].to_numpy()  # "plan = last 3 months' average"
    kinds = {BASE_LAST: "Baseline", BASE_MEAN: "Baseline",
             LR_NAME: "ML model", DT_NAME: "ML model", RF_NAME: "ML model"}
    test_rows = []
    for name, preds in test_preds.items():
        m = calculate_metrics(y_test, preds)
        test_rows.append({
            "Model": name, "Type": kinds[name], "MAE": m["MAE"], "RMSE": m["RMSE"],
            "R²": m["R2"], "MAPE (%)": m["MAPE"],
            "Budget Call Accuracy (%)": budget_call_accuracy(y_test, preds, simulated_budget),
        })
    test_df = pd.DataFrame(test_rows).sort_values("MAE").reset_index(drop=True)
    best_test = calculate_metrics(y_test, test_preds[best_name])

    actual, predicted = y_test.to_numpy(), test_preds[best_name]
    signed = predicted - actual
    error_analysis = pd.DataFrame({
        "Month": X_test.index.strftime("%Y-%m"),
        "Actual Expenses": actual,
        "Predicted Expenses": predicted,
        "Signed Error (Pred - Actual)": signed,
        "Absolute Error": np.abs(signed),
        "Error (%)": np.abs(signed) / np.where(actual == 0, np.nan, actual) * 100,
        "Direction": np.where(signed > 0, "Over-predicted", "Under-predicted"),
    })

    # ---- final model on all history, forecast next month
    final_model = build_model(best_name, model_params[best_name]).fit(X, y)
    forecast = predict_next_month(monthly, final_model)

    def span(frame):
        return f"{frame.index[0]:%Y-%m} to {frame.index[-1]:%Y-%m} ({len(frame)} months)"

    return {
        "monthly_series": monthly,
        "monthly_data": data,
        "model_results": results_df,
        "test_results": test_df,
        "best_model": best_name,
        "best_params": model_params[best_name],
        "beats_baseline": beats_baseline,
        "test_metrics": best_test,
        "typical_error": best_test["MAE"],
        "error_analysis": error_analysis,
        "next_month_prediction": forecast,
        "forecast_month": monthly.index[-1] + pd.offsets.MonthBegin(1),
        "final_model": final_model,
        "n_months": len(monthly),
        "split_info": {"train": span(X_train), "validation": span(X_val), "test": span(X_test)},
        "elapsed_seconds": time.perf_counter() - started,
    }