"""Train and evaluate the SpendWise models from the command line.

Run from the project root:   python src/train_models.py
Writes the fitted model, the full saved results the app loads (so the app does not
retrain on start-up, SOP-7.12) and the evaluation tables that the report uses.
"""
import json
from datetime import date
from pathlib import Path

import joblib
import numpy as np

from data_utils import load_and_validate
from expense_prediction import (CV_MAX_SPLITS, FEATURE_COLUMNS, RANDOM_SEED, TEST_FRACTION,
                                save_results, train_and_evaluate)

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "Personal_Finance_Dataset.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"


def main():
    np.random.seed(RANDOM_SEED)
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    df, notes = load_and_validate(DATA_PATH)
    for note in notes:
        print("DATA NOTE:", note)
    results = train_and_evaluate(df)

    if len(results["error_analysis"]) < 10:
        print(f"WARNING: only {len(results['error_analysis'])} test months; SOP-8.6 needs at "
              "least 10 error examples. Use a dataset with more months of history.")
    print("\nSPLIT (chronological):", results["split_info"])
    print("\nCROSS-VALIDATION (development months): MODEL COMPARISON")
    print(results["model_results"].round(2).to_string(index=False))
    print("\nTEST: ALL METHODS (scored once)")
    print(results["test_results"].round(3).to_string(index=False))
    print("\nSELECTED ML MODEL:", results["best_model"], results["best_params"])
    print("BEATS BASELINES IN CROSS-VALIDATION:", results["beats_baseline"])
    print("RECOMMENDED FORECAST METHOD:", results["recommended_method"])
    print("\nERROR ANALYSIS (selected ML model, test months)")
    print(results["error_analysis"].round(2).to_string(index=False))
    print("\nERROR CAUSES")
    print(results["error_summary"].round(2).to_string(index=False))
    print(f"\nNEXT MONTH ({results['forecast_month']:%Y-%m}) FORECAST:",
          round(results["next_month_prediction"], 2))

    results["model_results"].to_csv(REPORTS_DIR / "validation_comparison.csv", index=False)
    results["test_results"].to_csv(REPORTS_DIR / "final_model_comparison.csv", index=False)
    results["error_analysis"].to_csv(REPORTS_DIR / "error_analysis.csv", index=False)
    results["error_summary"].to_csv(REPORTS_DIR / "error_causes_summary.csv", index=False)

    joblib.dump(results["final_model"], MODELS_DIR / "best_expense_model.joblib")
    save_results(results, MODELS_DIR / "default_results.joblib")  # loaded by the app
    info = {
        "trained_on": str(date.today()),
        "data_file": DATA_PATH.name,
        "months_of_history": int(results["n_months"]),
        "selected_ml_model": results["best_model"],
        "recommended_method": results["recommended_method"],
        "tuned_params": results["best_params"],
        "features": FEATURE_COLUMNS,
        "random_seed": RANDOM_SEED,
        "split": {"test_fraction": TEST_FRACTION, "cv_folds": CV_MAX_SPLITS,
                  **results["split_info"]},
        "test_metrics_selected_ml_model": {k: float(v) for k, v in results["test_metrics"].items()},
        "next_month_forecast": float(results["next_month_prediction"]),
        "intended_use": "Personal budgeting and learning; not financial advice.",
    }
    (MODELS_DIR / "model_info.json").write_text(json.dumps(info, indent=2))
    print("\nModel, saved results and reports written to models/ and reports/.")


if __name__ == "__main__":
    main()