import json
import joblib
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error


def prepare_monthly_data(df):
    """Convert individual expense transactions into monthly totals."""

    data = df.copy()
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    data["Amount"] = pd.to_numeric(data["Amount"], errors="coerce")

    data = data.dropna(subset=["Date", "Amount"])
    expenses = data[
        data["Type"].astype(str).str.strip().str.lower() == "expense"
    ].copy()

    if expenses.empty:
        raise ValueError("No expense transactions were found.")

    expenses["Amount"] = expenses["Amount"].abs()

    monthly = (
        expenses.set_index("Date")["Amount"]
        .resample("MS")
        .sum()
    )

    # Create features using only information available before each month.
    features = pd.DataFrame(index=monthly.index)
    features["lag_1"] = monthly.shift(1)
    features["lag_2"] = monthly.shift(2)
    features["lag_3"] = monthly.shift(3)
    features["rolling_mean_3"] = monthly.shift(1).rolling(3).mean()

    month_number = monthly.index.month
    features["month_sin"] = np.sin(2 * np.pi * month_number / 12)
    features["month_cos"] = np.cos(2 * np.pi * month_number / 12)

    features["target"] = monthly
    return features.dropna()


def calculate_metrics(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted))
    }


def train_and_evaluate(df):
    data = prepare_monthly_data(df)

    if len(data) < 30:
        raise ValueError(
            "At least 30 usable monthly observations are recommended."
        )

    X = data.drop(columns="target")
    y = data["target"]

    # Chronological split: never randomly shuffle time-series data.
    n = len(data)
    test_size = max(10, int(np.ceil(n * 0.20)))
    validation_size = max(5, int(np.ceil(n * 0.15)))
    train_size = n - validation_size - test_size

    if train_size < 15:
        raise ValueError("Not enough observations for these data splits.")

    X_train = X.iloc[:train_size]
    y_train = y.iloc[:train_size]

    X_val = X.iloc[train_size:train_size + validation_size]
    y_val = y.iloc[train_size:train_size + validation_size]

    X_test = X.iloc[train_size + validation_size:]
    y_test = y.iloc[train_size + validation_size:]

    models = {
        "Linear Regression": make_pipeline(
            StandardScaler(),
            LinearRegression()
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            min_samples_leaf=2,
            random_state=42
        )
    }

    # Compare models using training and validation data.
    results = []

    baseline_train = X_train["lag_1"]
    baseline_val = X_val["lag_1"]

    results.append({
        "Model": "Last Month Baseline",
        "Training MAE": calculate_metrics(
            y_train, baseline_train
        )["MAE"],
        "Validation MAE": calculate_metrics(
            y_val, baseline_val
        )["MAE"]
    })

    fitted_models = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        fitted_models[name] = model

        train_predictions = model.predict(X_train)
        val_predictions = model.predict(X_val)

        results.append({
            "Model": name,
            "Training MAE": calculate_metrics(
                y_train, train_predictions
            )["MAE"],
            "Validation MAE": calculate_metrics(
                y_val, val_predictions
            )["MAE"]
        })

    results_df = pd.DataFrame(results).sort_values(
        "Validation MAE"
    )

    # Choose the best approach using validation results only.
    best_name = results_df.iloc[0]["Model"]

    # Final test set is evaluated only after model selection.
    if best_name == "Last Month Baseline":
        test_predictions = X_test["lag_1"].to_numpy()
    else:
        final_model = models[best_name]
        final_model.fit(
            pd.concat([X_train, X_val]),
            pd.concat([y_train, y_val])
        )
        test_predictions = final_model.predict(X_test)

    test_predictions = np.maximum(test_predictions, 0)

    test_metrics = calculate_metrics(y_test, test_predictions)

    error_analysis = pd.DataFrame({
        "Month": X_test.index.strftime("%Y-%m"),
        "Actual Expenses": y_test.to_numpy(),
        "Predicted Expenses": test_predictions,
        "Absolute Error": np.abs(
            y_test.to_numpy() - test_predictions
        )
    })

        # Save trained model and prediction information
    models_dir = Path(__file__).resolve().parent / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    next_month_prediction = float(
        max(0, predict_next_month(data, best_name, models))
    )

    # Save the selected ML model
    if best_name != "Last Month Baseline":
        model_path = models_dir / "best_expense_model.joblib"
        joblib.dump(models[best_name], model_path)

    # Save model information
    model_info = {
        "best_model": best_name,
        "training_data_months": len(data),
        "trained_through": str(data.index[-1].date()),
        "next_month_prediction": next_month_prediction,
        "test_metrics": {
            key: float(value)
            for key, value in test_metrics.items()
        }
    }

    with open(
        models_dir / "model_info.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(model_info, file, indent=4)

    return {
        "monthly_data": data,
        "model_results": results_df,
        "best_model": best_name,
        "test_metrics": test_metrics,
        "error_analysis": error_analysis,
        "next_month_prediction": next_month_prediction
    }


def predict_next_month(data, best_name, models):
    """Train on all available history and forecast the next month."""

    X = data.drop(columns="target")
    y = data["target"]

    if best_name == "Last Month Baseline":
        return float(y.iloc[-1])

    model = models[best_name]
    model.fit(X, y)

    next_month = data.index[-1] + pd.offsets.MonthBegin(1)
    last_values = y

    features = pd.DataFrame([{
        "lag_1": last_values.iloc[-1],
        "lag_2": last_values.iloc[-2],
        "lag_3": last_values.iloc[-3],
        "rolling_mean_3": last_values.iloc[-3:].mean(),
        "month_sin": np.sin(2 * np.pi * next_month.month / 12),
        "month_cos": np.cos(2 * np.pi * next_month.month / 12)
    }])

    return float(model.predict(features)[0])
