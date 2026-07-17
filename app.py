import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("model.pkl")
columns = joblib.load("columns.pkl")

st.set_page_config(page_title="Adult Income Classification")

st.title("💼 Adult Income Classification")
st.write("Predict whether a person's income is greater than 50K.")

# Inputs
age = st.slider("Age", 18, 90, 30)

hours = st.slider("Hours per Week", 1, 100, 40)

education = st.selectbox(
    "Education",
    ["Bachelors", "HS-grad", "Masters", "Doctorate", "Assoc", "Some-college"]
)

gender = st.selectbox(
    "Gender",
    ["Male", "Female"]
)

marital = st.selectbox(
    "Marital Status",
    ["Never-married", "Married-civ-spouse", "Divorced", "Widowed"]
)

occupation = st.selectbox(
    "Occupation",
    ["Tech-support", "Sales", "Exec-managerial", "Craft-repair",
     "Prof-specialty", "Other-service"]
)

if st.button("Predict Income"):

    data = pd.DataFrame([[0]*len(columns)], columns=columns)

    if "age" in data.columns:
        data["age"] = age

    if "hours-per-week" in data.columns:
        data["hours-per-week"] = hours

    # Fill one-hot encoded columns
    for col in data.columns:
        if education in col:
            data[col] = 1
        if gender in col:
            data[col] = 1
        if marital in col:
            data[col] = 1
        if occupation in col:
            data[col] = 1

    prediction = model.predict(data)

    st.subheader("Prediction Result")

    if prediction[0] == 1:
        st.success("✅ Income is likely greater than $50K")
    else:
        st.error("❌ Income is likely less than or equal to $50K")