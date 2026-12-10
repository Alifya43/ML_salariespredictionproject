from __future__ import annotations

from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


st.set_page_config(
    page_title="Employee Salary Insights",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded",
)

FEATURES = ["Department", "Division", "Gender", "Grade"]
TARGET = "Base_Salary"
DATA_PATH = Path(__file__).parent / "Employee_Salaries.csv"


@st.cache_data(show_spinner=False)
def read_csv_file(contents: bytes) -> pd.DataFrame:
    return pd.read_csv(BytesIO(contents))


def train_model(data: pd.DataFrame):
    usable = data[FEATURES + [TARGET]].copy()
    usable[TARGET] = pd.to_numeric(usable[TARGET], errors="coerce")
    usable = usable.dropna(subset=[TARGET])
    usable = usable[usable[TARGET].map(np.isfinite)]
    for feature in FEATURES:
        usable[feature] = usable[feature].map(
            lambda value: str(value) if pd.notna(value) else np.nan
        )
        if usable[feature].notna().sum() == 0:
            usable[feature] = "Unknown"

    if len(usable) < 5:
        raise ValueError("At least 5 rows with a numeric Base_Salary are needed to train and evaluate the model.")

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[("encoder", categorical_pipeline, FEATURES)]
    )
    model = Pipeline(
        steps=[("preprocessor", preprocessor), ("regressor", LinearRegression())]
    )

    x = usable[FEATURES]
    y = usable[TARGET]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42
    )
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)
    metrics = {
        "mae": mean_absolute_error(y_test, predicted),
        "rmse": np.sqrt(mean_squared_error(y_test, predicted)),
        "r2": r2_score(y_test, predicted) if len(y_test) > 1 else np.nan,
    }
    evaluation = pd.DataFrame(
        {"Actual salary": y_test.to_numpy(), "Predicted salary": predicted}
    )
    return model, usable, metrics, evaluation


def money(value: float) -> str:
    return f"${value:,.0f}"


st.title("💼 Employee Salary Insights")
st.caption("Explore salary patterns and estimate base salary with your linear regression model.")

with st.sidebar:
    st.subheader("Your dataset")
    uploaded_file = st.file_uploader("Upload Employee_Salaries.csv", type=["csv"])
    st.caption("Required columns: Department, Division, Gender, Grade, Base_Salary")
    st.divider()
    st.markdown("**Model**\n\nLinear Regression · one hot encoded categories · 80/20 evaluation split")

if uploaded_file is not None:
    source_label = uploaded_file.name
    raw_data = read_csv_file(uploaded_file.getvalue())
elif DATA_PATH.exists():
    source_label = DATA_PATH.name
    raw_data = read_csv_file(DATA_PATH.read_bytes())
else:
    st.info("Upload the `Employee_Salaries.csv` file used in your notebook to get started.")
    st.markdown(
        "### What the dashboard expects\n"
        "The notebook predicts **Base_Salary** from four categorical fields: "
        "**Department**, **Division**, **Gender**, and **Grade**. "
        "Add the CSV beside `app.py` or upload it in the sidebar."
    )
    st.stop()

missing_columns = [column for column in FEATURES + [TARGET] if column not in raw_data.columns]
if missing_columns:
    st.error("This CSV is missing required columns: " + ", ".join(missing_columns))
    st.stop()

try:
    model, data, metrics, evaluation = train_model(raw_data)
except ValueError as error:
    st.error(str(error))
    st.stop()

st.caption(f"Data source: {source_label} · {len(data):,} usable employee records")

overview_tab, predict_tab, data_tab = st.tabs(["Overview", "Predict salary", "Dataset"])

with overview_tab:
    median_salary = data[TARGET].median()
    mean_salary = data[TARGET].mean()
    lowest_salary = data[TARGET].min()
    highest_salary = data[TARGET].max()

    metric_columns = st.columns(4)
    metric_columns[0].metric("Employees", f"{len(data):,}")
    metric_columns[1].metric("Average base salary", money(mean_salary))
    metric_columns[2].metric("Median base salary", money(median_salary))
    r2_display = f"{metrics['r2']:.3f}" if np.isfinite(metrics["r2"]) else "N/A"
    metric_columns[3].metric("Model R²", r2_display)

    st.subheader("Salary distribution")
    distribution, chart_col = st.columns([1.6, 1])
    with distribution:
        bins = min(20, max(5, int(np.sqrt(len(data)))))
        salary_bins = pd.cut(data[TARGET], bins=bins)
        histogram = salary_bins.value_counts(sort=False).rename("Employees").to_frame()
        histogram.index = histogram.index.map(lambda interval: f"{interval.left:,.0f}–{interval.right:,.0f}")
        histogram.index.name = "Base salary range"
        st.bar_chart(histogram, y="Employees", color="#5267E8")
    with chart_col:
        st.markdown("**Model quality**")
        st.metric("Mean absolute error", money(metrics["mae"]), help="Average absolute difference between actual and predicted test salaries.")
        st.metric("Root mean squared error", money(metrics["rmse"]), help="Penalizes larger prediction errors more heavily.")
        st.caption(f"Evaluation split: 20% held out. Salary range in data: {money(lowest_salary)} to {money(highest_salary)}.")

    st.subheader("Median salary by department")
    department_salary = (
        data.groupby("Department", dropna=False)[TARGET]
        .median()
        .sort_values(ascending=False)
        .head(12)
        .sort_values()
        .rename("Median base salary")
        .to_frame()
    )
    department_salary.index = department_salary.index.fillna("Missing")
    st.bar_chart(department_salary, x_label="Median base salary", color="#12A594", horizontal=True)

    with st.expander("How to read the model metrics"):
        st.write(
            "MAE and RMSE are measured in the same units as Base_Salary; smaller values mean "
            "predictions were closer on the held-out records. R² summarizes how much of the "
            "held-out salary variation the model explains. These results describe this dataset "
            "and split, and should not be treated as a guarantee for an individual salary decision."
        )

with predict_tab:
    st.subheader("Estimate a base salary")
    st.write("Choose employee attributes, then submit to get the model estimate.")
    with st.form("salary_prediction"):
        fields = st.columns(2)
        choices = {}
        for index, feature in enumerate(FEATURES):
            values = data[feature].dropna().astype(str).unique().tolist()
            values = sorted(values, key=str.casefold)
            if not values:
                values = ["Unknown"]
            choices[feature] = fields[index % 2].selectbox(feature, values, key=f"predict_{feature}")
        submitted = st.form_submit_button("Estimate salary", type="primary", use_container_width=True)

    if submitted:
        input_row = pd.DataFrame([choices], columns=FEATURES)
        prediction = float(model.predict(input_row)[0])
        st.success(f"Estimated base salary: {money(prediction)}")
        st.caption("This estimate comes from the linear regression model trained on the uploaded dataset.")

    st.subheader("Actual vs. predicted on the test split")
    st.scatter_chart(evaluation, x="Actual salary", y="Predicted salary", color="#5267E8")

with data_tab:
    st.subheader("Dataset preview")
    st.dataframe(data.head(100), use_container_width=True, hide_index=True)
    missing_summary = raw_data[FEATURES + [TARGET]].isna().sum().rename("Missing values").to_frame()
    quality_col, category_col = st.columns(2)
    with quality_col:
        st.markdown("**Missing values in source data**")
        st.dataframe(missing_summary, use_container_width=True)
    with category_col:
        st.markdown("**Distinct input categories**")
        category_counts = data[FEATURES].nunique(dropna=True).rename("Unique values").to_frame()
        st.dataframe(category_counts, use_container_width=True)

st.caption("Model setup follows Salaryprediction (1).ipynb: categorical inputs, one hot encoding, LinearRegression, and an 80/20 split with random_state=42.")
