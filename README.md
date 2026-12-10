# Employee Salary Insights

A Streamlit dashboard based on `Salaryprediction (1).ipynb`. It trains a categorical Linear Regression pipeline from `Employee_Salaries.csv`, reports held-out evaluation metrics, summarizes salary patterns, and estimates salary for selected employee attributes.

## Run locally

1. Install dependencies: `python -m pip install -r requirements.txt`
2. Put `Employee_Salaries.csv` next to `app.py`, or upload it in the dashboard.
3. Start the app: `python -m streamlit run app.py`

The CSV must include `Department`, `Division`, `Gender`, `Grade`, and `Base_Salary`. The dashboard uses an 80/20 train/test split with `random_state=42`, one hot encodes categorical features, and fills missing feature values with each column's most frequent value.
