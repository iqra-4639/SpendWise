"""Monthly expense forecasting for SpendWise.

Pipeline: transactions -> monthly expense totals -> lag / rolling / seasonal
features -> chronological development / test split -> expanding-window
cross-validation on the development part -> two regression models plus two
baselines -> one final test score per method -> forecast for next month.

Leakage control (SOP-8.1, 8.2):
  * Every feature for month t uses only months before t (shift(1) before rolling).
  * The split is chronological: development months come before test months.
  * The scaler lives inside the pipeline, so it is fitted on training rows only.
  * Model choice and tree tuning use cross-validation on the development months
    only; every validation fold lies after its training months (no shuffling).
  * The test months are scored once per method, for the final report.
"""
import hashlib
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from diagnostics import noise_floor

RANDOM_SEED = 42
TEST_FRACTION = 0.20
CV_MAX_SPLITS = 5          # number of expanding-window validation folds
MIN_TRAIN_MONTHS = 5       # smallest training window used inside cross-validation
MIN_USABLE_MONTHS = 12
HISTORY_MONTHS_NEEDED = 6  # longest look-back used by a feature (rolling_mean_6)
RESULTS_VERSION = 2        # bump when the saved results layout changes

FEATURE_COLUMNS = [
    "time_index", "lag_1", "lag_2", "lag_3",
    "rolling_mean_3", "rolling_mean_6", "month_sin", "month_cos",
]

LR_NAME = "Multiple Linear Regression"
DT_NAME = "Decision Tree Regression"
BASE_LAST = "Last Month Baseline"
BASE_MEAN = "Training Average Baseline"
ML_MODELS = [LR_NAME, DT_NAME]
BASELINES = [BASE_LAST, BASE_MEAN]

# Small grid searched with cross-validation on the development months only.
TREE_GRID = [{"max_depth": d, "min_samples_leaf": leaf}
             for d in (2, 3, 4, 5, 6) for leaf in (1, 2, 3, 4)]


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


def data_fingerprint(monthly):
    """Short hash of the monthly totals, used to check a saved model fits the data."""
    text = ",".join(f"{d:%Y-%m}:{v:.2f}" for d, v in monthly.items())
    return hashlib.sha1(text.encode()).hexdigest()[:16]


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
    raise ValueError(f"Unknown model: {name}")


def _predict_method(name, params, X_train, y_train, X_eval):
    """Fit `name` on the training rows; return (train_predictions, eval_predictions)."""
    if name == BASE_LAST:
        return X_train["lag_1"].to_numpy(), X_eval["lag_1"].to_numpy()
    if name == BASE_MEAN:
        mean = float(y_train.mean())
        return np.full(len(X_train), mean), np.full(len(X_eval), mean)
    model = build_model(name, params).fit(X_train, y_train)
    return _clip(model.predict(X_train)), _clip(model.predict(X_eval))


# ------------------------------------------------------ cross-validation
def make_cv_folds(n_dev):
    """Expanding-window folds over `n_dev` months: [(train_idx, validation_idx), ...].

    Each fold trains on every month before its validation block, so the model never
    sees the future. The blocks are the last `k * block` months of the development set.
    """
    block = 3 if (n_dev - MIN_TRAIN_MONTHS) // 3 >= 3 else 2
    k = min(CV_MAX_SPLITS, (n_dev - MIN_TRAIN_MONTHS) // block)
    if k < 2:
        raise ValueError("Not enough months to run cross-validation.")
    folds = []
    for i in range(k):
        stop = n_dev - (k - 1 - i) * block
        start = stop - block
        folds.append((np.arange(0, start), np.arange(start, stop)))
    return folds


def cross_validate_method(name, params, X, y, folds):
    """Mean and spread of validation MAE over the folds, plus mean training MAE."""
    train_maes, val_maes, val_mapes = [], [], []
    for tr, va in folds:
        p_tr, p_va = _predict_method(name, params, X.iloc[tr], y.iloc[tr], X.iloc[va])
        train_maes.append(calculate_metrics(y.iloc[tr], p_tr)["MAE"])
        m = calculate_metrics(y.iloc[va], p_va)
        val_maes.append(m["MAE"])
        val_mapes.append(m["MAPE"])
    return {
        "train_mae": float(np.mean(train_maes)),
        "val_mae": float(np.mean(val_maes)),
        "val_std": float(np.std(val_maes)),   # divide by K, as in the lecture handout
        "val_mape": float(np.mean(val_mapes)),
    }


def tune_model(name, grid, X, y, folds):
    """Pick the settings with the lowest cross-validated MAE (development data only)."""
    best_params, best_mae = None, np.inf
    for params in grid:
        mae = cross_validate_method(name, params, X, y, folds)["val_mae"]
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


# ------------------------------------------------------------ error causes
def label_error_causes(err, dev_series):
    """Add a 'Likely Cause' column to the error table (rule-based and explainable).

    Thresholds come from the development months only, never from the test months.
    """
    mean, std = float(dev_series.mean()), float(dev_series.std())
    hi, lo = mean + std, mean - std
    causes = []
    for _, row in err.iterrows():
        month = int(str(row["Month"])[5:7])
        actual, pred = row["Actual Expenses"], row["Predicted Expenses"]
        if actual > hi:
            causes.append("Unusually high month (spending spike not visible in history)")
        elif actual < lo:
            causes.append("Unusually low month (few or small purchases)")
        elif month in (11, 12) and pred < actual:
            causes.append("Seasonal peak under-predicted (shopping/travel)")
        elif abs(pred - mean) < 0.05 * mean:
            causes.append("Model fell back to the long-run average")
        else:
            causes.append("Ordinary month-to-month variation (noisy monthly totals)")
    out = err.copy()
    out["Likely Cause"] = causes
    return out


# --------------------------------------------------------------- evaluation
def train_and_evaluate(df):
    """Cross-validate, test and forecast; return everything the app and report need."""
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
    n_dev = n - test_size
    X, y = data[FEATURE_COLUMNS], data["target"]
    X_dev, y_dev = X.iloc[:n_dev], y.iloc[:n_dev]
    X_test, y_test = X.iloc[n_dev:], y.iloc[n_dev:]
    folds = make_cv_folds(n_dev)

    # ---- cross-validation on the development months: tuning + model choice
    model_params = {LR_NAME: None,
                    DT_NAME: tune_model(DT_NAME, TREE_GRID, X_dev, y_dev, folds)}
    kinds = {BASE_LAST: "Baseline", BASE_MEAN: "Baseline",
             LR_NAME: "ML model", DT_NAME: "ML model"}
    rows = []
    for name in BASELINES + ML_MODELS:
        cv = cross_validate_method(name, model_params.get(name), X_dev, y_dev, folds)
        rows.append({
            "Model": name, "Type": kinds[name],
            "Training MAE": cv["train_mae"], "Validation MAE": cv["val_mae"],
            "Validation MAE Std": cv["val_std"], "Validation MAPE (%)": cv["val_mape"],
            "Gap (Val - Train MAE)": cv["val_mae"] - cv["train_mae"],
        })
    results_df = pd.DataFrame(rows).sort_values("Validation MAE").reset_index(drop=True)

    ml_rows = results_df[results_df["Type"] == "ML model"]
    best_name = ml_rows.iloc[0]["Model"]  # lowest cross-validated MAE among ML models
    base_rows = results_df[results_df["Type"] == "Baseline"]
    best_baseline_mae = base_rows["Validation MAE"].min()
    best_baseline_name = base_rows.iloc[0]["Model"]
    beats_baseline = bool(ml_rows.iloc[0]["Validation MAE"] < best_baseline_mae)

    # ---- final test: refit on all development months, score each method once
    test_preds = {}
    for name in BASELINES + ML_MODELS:
        _, test_preds[name] = _predict_method(name, model_params.get(name),
                                              X_dev, y_dev, X_test)
    simulated_budget = X_test["rolling_mean_3"].to_numpy()  # "plan = last 3 months' average"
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

    # ---- error analysis of the selected ML model on the test months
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
    error_analysis = label_error_causes(error_analysis, y_dev)
    error_summary = (error_analysis.groupby("Likely Cause")
                     .agg(Months=("Month", "count"), **{"Mean Abs Error": ("Absolute Error", "mean")})
                     .sort_values("Months", ascending=False).reset_index())

    # ---- final models on all history, forecast next month
    final_model = build_model(best_name, model_params[best_name]).fit(X, y)
    ml_forecast = predict_next_month(monthly, final_model)
    baseline_forecast = float(y.mean())
    if beats_baseline:
        recommended, forecast = best_name, ml_forecast
        reason = (f"{best_name} had lower cross-validated error than the best baseline "
                  f"({best_baseline_name}).")
    else:
        recommended, forecast = BASE_MEAN, baseline_forecast
        reason = (f"{best_name} did not beat the simple average in cross-validation, so the "
                  "average is shown as the forecast. This is an honest result: monthly "
                  "totals in this data have little pattern for a model to learn.")
    rec_test = test_df[test_df["Model"] == recommended].iloc[0]

    def span(frame):
        return f"{frame.index[0]:%Y-%m} to {frame.index[-1]:%Y-%m} ({len(frame)} months)"

    first_val = X_dev.index[folds[0][1][0]]
    return {
        "monthly_series": monthly,
        "monthly_data": data,
        "model_results": results_df,
        "test_results": test_df,
        "best_model": best_name,
        "best_params": model_params[best_name],
        "beats_baseline": beats_baseline,
        "recommended_method": recommended,
        "recommendation_reason": reason,
        "ml_forecast": ml_forecast,
        "baseline_forecast": baseline_forecast,
        "test_metrics": best_test,
        "typical_error": float(rec_test["MAE"]),
        "error_analysis": error_analysis,
        "error_summary": error_summary,
        "next_month_prediction": forecast,
        "forecast_month": monthly.index[-1] + pd.offsets.MonthBegin(1),
        "final_model": final_model,
        "n_months": len(monthly),
        "split_info": {
            "development": span(X_dev),
            "test": span(X_test),
            "cross_validation": (f"{len(folds)} expanding-window folds of {len(folds[0][1])} "
                                 f"months each, validating from {first_val:%Y-%m}"),
        },
        "noise": noise_floor(monthly) if len(monthly) >= 6 else None,
        "fingerprint": data_fingerprint(monthly),
        "trained_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
        "version": RESULTS_VERSION,
        "elapsed_seconds": time.perf_counter() - started,
    }


# ------------------------------------------------------------ save and load
def save_results(results, path):
    """Store a full training result so the app can load it instead of retraining."""
    joblib.dump(results, path)


def load_saved_results(path, monthly):
    """Return saved results if they exist and were trained on this exact data, else None."""
    try:
        saved = joblib.load(path)
    except Exception:  # missing, corrupt or from an incompatible library version
        return None
    if (saved.get("version") == RESULTS_VERSION
            and saved.get("fingerprint") == data_fingerprint(monthly)):
        return saved
    return None