import streamlit as st
import pandas as pd
import pickle
import numpy as np
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Employee Attrition Predictor", layout="centered")

st.title("📉 Employee Attrition Prediction System")
st.write("Predict whether an employee is at risk of leaving the organization.")

# ---------------- LOAD FILES ----------------
with open("models/attrition_logistic_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("models/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("models/feature_names.pkl", "rb") as f:
    feature_names = pickle.load(f)

# Optional historical sentiment dataset
try:
    df_feedback = pd.read_csv("data/processed/employee_feedback_with_sentiment.csv")
except:
    df_feedback = None

# ---------------- SENTIMENT SETUP ----------------
analyzer = SentimentIntensityAnalyzer()

def get_sentiment(text):
    score = analyzer.polarity_scores(text)
    compound = score["compound"]

    if compound >= 0.05:
        sentiment = "Positive"
    elif compound <= -0.05:
        sentiment = "Negative"
    else:
        sentiment = "Neutral"

    return sentiment, compound
def detect_reasons(feedback):
    feedback = feedback.lower()

    reasons = []

    keywords = {
        "High Workload": ["workload", "pressure", "stress", "burden", "too much work"],
        "Salary Dissatisfaction": ["salary", "pay", "income", "compensation", "underpaid"],
        "Poor Management Support": ["manager", "management", "boss", "supportive", "leadership"],
        "Overtime Stress": ["overtime", "late hours", "extra hours", "overworked"],
        "Lack of Growth": ["promotion", "growth", "career", "opportunity", "future"],
        "Poor Work-Life Balance": ["work life balance", "family time", "personal life"],
        "Team Issues": ["team", "colleagues", "coworkers", "conflict"],
        "Travel Fatigue": ["travel", "business trip", "frequent travel"]
    }

    for reason, words in keywords.items():
        for word in words:
            if word in feedback:
                reasons.append(reason)
                break

    if not reasons:
        reasons.append("General Dissatisfaction")

    return reasons

# ---------------- SIDEBAR INPUTS ----------------
st.sidebar.header("Employee Information")

age = st.sidebar.slider("Age", 18, 60, 30)
monthly_income = st.sidebar.number_input("Monthly Income", 1000, 200000, 30000)
total_working_years = st.sidebar.slider("Total Working Years", 0, 40, 5)
years_at_company = st.sidebar.slider("Years At Company", 0, 40, 3)
job_satisfaction = st.sidebar.slider("Job Satisfaction (1–4)", 1, 4, 3)
work_life_balance = st.sidebar.slider("Work Life Balance (1–4)", 1, 4, 3)
overtime = st.sidebar.selectbox("OverTime", ["Yes", "No"])

# ---------------- FEEDBACK INPUT ----------------
st.subheader("🗣 Employee Feedback Analysis")
feedback = st.text_area(
    "Enter Employee Feedback",
    placeholder="Example: Work pressure is too high and manager is not supportive."
)

# ---------------- PREPARE INPUT ----------------
input_data = {
    "Age": age,
    "MonthlyIncome": monthly_income,
    "TotalWorkingYears": total_working_years,
    "YearsAtCompany": years_at_company,
    "JobSatisfaction": job_satisfaction,
    "WorkLifeBalance": work_life_balance,
    "OverTime_Yes": 1 if overtime == "Yes" else 0
}

input_df = pd.DataFrame([input_data])

for col in feature_names:
    if col not in input_df.columns:
        input_df[col] = 0

input_df = input_df[feature_names]
input_scaled = scaler.transform(input_df)

# ---------------- PREDICTION ----------------
if st.button("Predict Attrition Risk"):

    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    st.subheader("📊 Prediction Result")

    if prediction == 1:
        st.error(f"⚠️ High Attrition Risk\n\nProbability: {probability:.2f}")
    else:
        st.success(f"✅ Low Attrition Risk\n\nProbability: {probability:.2f}")

    # -------- SENTIMENT RESULT --------
    if feedback.strip() != "":
        sentiment, score = get_sentiment(feedback)

        st.subheader("💬 Sentiment Analysis")
        st.write("Sentiment:", sentiment)
        st.write("Sentiment Score:", round(score, 3))

        # Detect Reasons
        reasons = detect_reasons(feedback)

        st.subheader("🔍 Possible Reasons for Attrition")
        for r in reasons:
            st.write("•", r)

        # Final Combined Risk
        if probability > 0.60 and score < 0:
            risk = "High Risk"
        elif probability > 0.40:
            risk = "Medium Risk"
        else:
            risk = "Low Risk"

        st.subheader("🚀 Final Risk Analysis")
        st.write("Risk Level:", risk)

        if risk == "High Risk":
            st.error("🚨 Immediate HR Attention Required")
        elif risk == "Medium Risk":
            st.warning("⚠ Monitor Employee Closely")
        else:
            st.success("✅ Stable Employee")

    else:
        st.info("Tip: Add employee feedback for sentiment-based risk analysis.")

# ---------------- OPTIONAL DATA VIEW ----------------
if df_feedback is not None:
    with st.expander("📂 View Historical Feedback Dataset"):
        st.dataframe(df_feedback.head(10))