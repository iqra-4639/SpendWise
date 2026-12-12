
import pandas as pd
from spending_patterns import analyze_spending_patterns

df = pd.read_csv("data/Personal_Finance_Dataset.csv")

results = analyze_spending_patterns(df)

print("\n========== SPENDING PATTERNS ==========")

print("\nHighest Spending Category:")
print(results["highest_category"])

print("\nHighest Category Spending:")
print(round(results["highest_category_amount"], 2))

print("\nAverage Monthly Spending:")
print(round(results["average_monthly_spending"], 2))

print("\nCategory Spending:")
print(results["category_totals"].round(2))

print("\nCategory Percentages:")
print(results["category_percentages"].round(2))

print("\nMonthly Spending:")
print(results["monthly_totals"].round(2))

print("\nLatest Three Months vs Previous Three Months:")
print(results["spending_change_percent"])

print("\nSpending pattern analysis completed!")
