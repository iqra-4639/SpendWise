"""Train and evaluate the SpendWise models from the command line.

Run from the project root:   python src/train_models.py
Writes the fitted model, its metadata and the evaluation tables that the
report uses (reports/final_model_comparison.csv, reports/error_analysis.csv).
"""
import json
from datetime import date
from pathlib import Path

import joblib
import numpy as np

from data_utils import load_and_validate
from expense_prediction import (FEATURE_COLUMNS, RANDOM_SEED, TEST_FRACTION,
                                VALIDATION_FRACTION, train_and_evaluate)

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
    print("\nVALIDATION: MODEL COMPARISON")
    print(results["model_results"].round(2).to_string(index=False))
    print("\nTEST: ALL METHODS")
    print(results["test_results"].round(3).to_string(index=False))
    print("\nSELECTED MODEL:", results["best_model"], results["best_params"])
    print("BEATS BASELINES ON VALIDATION:", results["beats_baseline"])
    print("\nERROR ANALYSIS (best model, test months)")
    print(results["error_analysis"].round(2).to_string(index=False))
    print(f"\nNEXT MONTH ({results['forecast_month']:%Y-%m}) PREDICTION:",
          round(results["next_month_prediction"], 2))

    results["model_results"].to_csv(REPORTS_DIR / "validation_comparison.csv", index=False)
    results["test_results"].to_csv(REPORTS_DIR / "final_model_comparison.csv", index=False)
    results["error_analysis"].to_csv(REPORTS_DIR / "error_analysis.csv", index=False)

    joblib.dump(results["final_model"], MODELS_DIR / "best_expense_model.joblib")
    info = {
        "trained_on": str(date.today()),
        "data_file": DATA_PATH.name,
        "months_of_history": int(results["n_months"]),
        "selected_model": results["best_model"],
        "tuned_params": results["best_params"],
        "features": FEATURE_COLUMNS,
        "random_seed": RANDOM_SEED,
        "split": {"test_fraction": TEST_FRACTION, "validation_fraction": VALIDATION_FRACTION,
                  **results["split_info"]},
        "test_metrics": {k: float(v) for k, v in results["test_metrics"].items()},
        "next_month_prediction": float(results["next_month_prediction"]),
        "intended_use": "Personal budgeting and learning; not financial advice.",
    }
    (MODELS_DIR / "model_info.json").write_text(json.dumps(info, indent=2))
    print("\nModel and reports saved to models/ and reports/.")


if __name__ == "__main__":
    main()
