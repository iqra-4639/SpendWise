
import pandas as pd

from expense_prediction import train_and_evaluate

# Load the transaction dataset
df = pd.read_csv("data/Personal_Finance_Dataset.csv")

# Train and evaluate the models
results = train_and_evaluate(df)

# Display results
print("\nMODEL COMPARISON")
print(results["model_results"])

print("\nBEST MODEL")
print(results["best_model"])

print("\nTEST METRICS")
print(results["test_metrics"])

print("\nNEXT MONTH PREDICTION")
print(results["next_month_prediction"])

print("\nMODEL SAVED SUCCESSFULLY!")
