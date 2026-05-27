import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

st.set_page_config(page_title="Insurance RF Regression", page_icon="💰", layout="wide")

model = joblib.load("models/post_tuned_rf_regressor.pkl")
encoders = joblib.load("models/label_encoders.pkl")

df = pd.read_csv("data/insurance.csv")

st.title("💰 Insurance Cost Prediction using Random Forest")

st.subheader("Dataset Preview")
st.dataframe(df.head())

fig = px.scatter(
    df,
    x="age",
    y="charges",
    color="smoker",
    title="Insurance Charges Analysis"
)

st.plotly_chart(fig, use_container_width=True)

st.subheader("💰 Predict Insurance Charges")

age = st.slider("Age", 18, 65, 30)

sex = st.selectbox("Sex", encoders['sex'].classes_)

bmi = st.slider("BMI", 15.0, 50.0, 28.0)

children = st.slider("Children", 0, 5, 1)

smoker = st.selectbox("Smoker", encoders['smoker'].classes_)

region = st.selectbox("Region", encoders['region'].classes_)

if st.button("Predict Charges"):

    input_data = np.array([[
        age,
        encoders['sex'].transform([sex])[0],
        bmi,
        children,
        encoders['smoker'].transform([smoker])[0],
        encoders['region'].transform([region])[0]
    ]])

    prediction = model.predict(input_data)[0]

    st.success(f"Estimated Insurance Charges: ${prediction:.2f}")
