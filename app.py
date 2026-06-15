import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

st.title("Student Depression Prediction System")

st.write(
    "This application predicts student depression risk based on academic, lifestyle, and personal factors."
)

@st.cache_resource
def train_model():
    df = pd.read_csv("Student Depression Dataset.csv")

    target = "Depression"

    df = df.dropna()

    X = df.drop(columns=[target])
    y = df[target]

    X = pd.get_dummies(X, drop_first=True)

    model = RandomForestClassifier(
        n_estimators=50,
        max_depth=10,
        random_state=42
    )

    model.fit(X, y)

    return model, X.columns.tolist()

model, features = train_model()

gender = st.selectbox("Gender", ["Male", "Female"])
age = st.number_input("Age", min_value=15, max_value=60, value=21)

academic_pressure = st.slider("Academic Pressure", 0, 5, 3)
work_pressure = st.slider("Work Pressure", 0, 5, 1)

cgpa = st.number_input("CGPA", min_value=0.0, max_value=10.0, value=7.0)

study_satisfaction = st.slider("Study Satisfaction", 0, 5, 3)
job_satisfaction = st.slider("Job Satisfaction", 0, 5, 1)

work_study_hours = st.slider("Work/Study Hours", 0, 12, 6)
financial_stress = st.slider("Financial Stress", 0, 5, 3)

severe_distress_history = st.selectbox(
    "History of severe emotional distress",
    ["No", "Yes"]
)

family_history = st.selectbox(
    "Family History of Mental Illness",
    ["No", "Yes"]
)

if st.button("Predict"):

    input_data = pd.DataFrame([[0] * len(features)], columns=features)

    if "Gender_Male" in input_data.columns:
        input_data["Gender_Male"] = 1 if gender == "Male" else 0

    if "Age" in input_data.columns:
        input_data["Age"] = age

    if "Academic Pressure" in input_data.columns:
        input_data["Academic Pressure"] = academic_pressure

    if "Work Pressure" in input_data.columns:
        input_data["Work Pressure"] = work_pressure

    if "CGPA" in input_data.columns:
        input_data["CGPA"] = cgpa

    if "Study Satisfaction" in input_data.columns:
        input_data["Study Satisfaction"] = study_satisfaction

    if "Job Satisfaction" in input_data.columns:
        input_data["Job Satisfaction"] = job_satisfaction

    if "Work/Study Hours" in input_data.columns:
        input_data["Work/Study Hours"] = work_study_hours

    if "Financial Stress" in input_data.columns:
        input_data["Financial Stress"] = financial_stress

    if "Have you ever had suicidal thoughts ?_Yes" in input_data.columns:
        input_data["Have you ever had suicidal thoughts ?_Yes"] = (
            1 if severe_distress_history == "Yes" else 0
        )

    if "Family History of Mental Illness_Yes" in input_data.columns:
        input_data["Family History of Mental Illness_Yes"] = (
            1 if family_history == "Yes" else 0
        )

    prediction = model.predict(input_data)[0]

    if prediction == 1:
        st.error("High Depression Risk")
    else:
        st.success("Low Depression Risk")