# SpendWise: Personal Expense Analysis and Spending Prediction

CS-451 Artificial Intelligence, Fall 2026, IIUI. **Track B (Product)**.
Team: Hafsa Batool (4604, lead), Iqra Fatima (4639). Demo: [ADD DEPLOYED LINK].

SpendWise summarises a user's transactions (totals, categories, months), forecasts next month's expenses with machine learning, compares the forecast with a budget and offers a what-if simulator. It is for analysis and learning, **not financial advice**.

## 🚀 Run it

```bash
python -m venv venv && venv\Scripts\activate     # Windows (use source venv/bin/activate on Mac/Linux)
pip install -r requirements.txt
streamlit run app/app.py
Notebooks in notebooks/ run top to bottom locally or in Colab ("Open in Colab" links inside each notebook; set REPO_URL once).

🛠️ Retrain and test
bash
python src/train_models.py       # writes models/ and reports/ (the app loads the saved result, it does not retrain on start)
python -m pytest tests -q
Uploading your own file trains once on that file (about a second) and shows how long it took.

🧠 Model summary (SOP-9.5)
Intended use: Personal budgeting and learning. Not for financial, legal or medical decisions.

Data: Kaggle "Personal Finance Data" (synthetic), see data/README.md.

Task: Predict next month's total expenses from earlier months (lags, rolling means, month of year).

Models: Multiple Linear Regression and Decision Tree Regression, compared with a Training Average baseline and a Last Month baseline.

Evaluation: Chronological split; last 20% of months held out as test (scored once); model choice and tree tuning by expanding-window cross-validation on the earlier months; metrics MAE, RMSE, R², MAPE. Seed 42.

Honest result: Because the synthetic dataset lacks a predictable temporal pattern (correlation ≈ 0.18), the ML models did not beat the simple baselines. The app automatically detects this and uses the Last Month Baseline for the most reliable forecast. (If real data with patterns is uploaded, the app will automatically switch to the best ML model).

Known limits: The Kaggle monthly totals have almost no month-to-month pattern, so one-month errors stay around 20% for every method (see notebook 06 and the in-app "How predictable is this data?" box).

During development: A Random Forest was also tried; it was removed to keep the two models named in the proposal.

🗂️ Repository map
app/ — Streamlit app

src/ — Data loading, features, models, diagnostics, training script

notebooks/ — 01 EDA, 02 early preprocessing, 03 baseline and features, 04 training and validation, 05 final test and error analysis, 06 noise floor and control

models/ — Saved model and results

reports/ — Result tables

tests/ — Pytest

make_test_data.py — Control data generator

📝 AI-use statement
[Write your own: tools used (e.g. an AI assistant for code drafting and debugging), what you changed, what you wrote yourselves. SOP-9.7.]
