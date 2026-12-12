
import pandas as pd
from expense_prediction import train_and_evaluate

df = pd.read_csv("data/Personal_Finance_Dataset.csv")

results = train_and_evaluate(df)

print("\nMODEL COMPARISON")
print(results["model_results"].to_string(index=False))

print("\nSELECTED MODEL")
print(results["best_model"])

print("\nTEST RESULTS")
print(results["test_metrics"])

print("\nNEXT MONTH EXPENSE PREDICTION")
print(round(results["next_month_prediction"], 2))

print("\nTEST ERROR ANALYSIS")
print(results["error_analysis"].to_string(index=False))
