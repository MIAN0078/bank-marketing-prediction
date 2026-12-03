
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Page Configuration
st.set_page_config(
    page_title="Bank Marketing Prediction",
    page_icon="🏦",
    layout="wide"
)

# Load trained model
MODEL_PATH = Path(__file__).parent / "bank_marketing_final_model.joblib"
model = joblib.load(MODEL_PATH)

# Application Title
st.title("🏦 Bank Term Deposit Subscription Prediction")

st.write(
    "This application uses Machine Learning to predict "
    "whether a bank customer is likely to subscribe to a term deposit."
)

st.divider()

# Project Information
st.header("1. Project Overview")

st.write("""
**Problem:** Banks need to identify customers who are likely
to subscribe to term deposits.

**Solution:** A trained Gradient Boosting model analyzes
customer information and predicts subscription likelihood.

**Dataset:** UCI Bank Marketing Dataset (45,211 records).
""")

# Model Information
st.header("2. Model Evaluation")

col1, col2, col3 = st.columns(3)

col1.metric("Selected Model", "Gradient Boosting")
col2.metric("Test F1 Score", "0.3746")
col3.metric("Test ROC-AUC", "0.7964")

st.write("Performance comparison of five optimized models:")

comparison_data = pd.DataFrame({
    "Algorithm": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "Gradient Boosting",
        "Extra Trees"
    ],
    "Accuracy": [0.7532, 0.8612, 0.8973, 0.8933, 0.8928],
    "Precision": [0.2654, 0.3773, 0.6817, 0.5959, 0.6032],
    "Recall": [0.6276, 0.2864, 0.2287, 0.2732, 0.2457],
    "F1 Score": [0.3730, 0.3256, 0.3425, 0.3746, 0.3492],
    "ROC-AUC": [0.7713, 0.6839, 0.7930, 0.7964, 0.7752]
})

st.dataframe(comparison_data, use_container_width=True)

st.divider()

# Customer Input Form
st.header("3. Customer Information")

st.write("Enter the customer's details below to generate a prediction.")

with st.form("customer_form"):

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", min_value=18, max_value=100, value=35)
        job = st.selectbox("Job", [
            "admin.", "blue-collar", "entrepreneur", "housemaid",
            "management", "retired", "self-employed", "services",
            "student", "technician", "unemployed", "unknown"
        ])

        marital = st.selectbox(
            "Marital Status",
            ["married", "single", "divorced", "unknown"]
        )

        education = st.selectbox(
            "Education",
            ["primary", "secondary", "tertiary", "unknown"]
        )

        default = st.selectbox("Credit in Default", ["no", "yes"])
        balance = st.number_input("Average Yearly Balance", value=1000)

        housing = st.selectbox("Housing Loan", ["no", "yes"])
        loan = st.selectbox("Personal Loan", ["no", "yes"])

    with col2:
        contact = st.selectbox(
            "Contact Communication Type",
            ["cellular", "telephone", "unknown"]
        )

        day = st.number_input("Last Contact Day", 1, 31, 15)

        month = st.selectbox(
            "Last Contact Month",
            ["jan", "feb", "mar", "apr", "may", "jun",
             "jul", "aug", "sep", "oct", "nov", "dec"]
        )

        campaign = st.number_input(
            "Number of Contacts During This Campaign",
            min_value=1,
            value=1
        )

        pdays = st.number_input(
            "Days Since Previous Contact (-1 if never contacted)",
            min_value=-1,
            value=-1
        )

        previous = st.number_input(
            "Number of Contacts Before This Campaign",
            min_value=0,
            value=0
        )

        poutcome = st.selectbox(
            "Previous Campaign Outcome",
            ["unknown", "failure", "other", "success"]
        )

    submitted = st.form_submit_button("Predict Subscription")

# Prediction
if submitted:

    previously_contacted = 1 if pdays != -1 else 0

    customer_data = pd.DataFrame([{
        "age": age,
        "job": job,
        "marital": marital,
        "education": education,
        "default": default,
        "balance": balance,
        "housing": housing,
        "loan": loan,
        "contact": contact,
        "day": day,
        "month": month,
        "campaign": campaign,
        "pdays": pdays,
        "previous": previous,
        "poutcome": poutcome,
        "previously_contacted": previously_contacted
    }])

    prediction = model.predict(customer_data)[0]
    probability = model.predict_proba(customer_data)[0]

    st.divider()
    st.header("4. Prediction Result")

    subscription_probability = probability[1] * 100
    non_subscription_probability = probability[0] * 100

    if prediction == 1:
        st.success("Prediction: Customer is likely to subscribe!")
    else:
        st.warning("Prediction: Customer is unlikely to subscribe.")

    st.write(
        f"Subscription Probability: {subscription_probability:.2f}%"
    )

    st.write(
        f"Non-Subscription Probability: {non_subscription_probability:.2f}%"
    )

    st.progress(float(probability[1]))

    st.info(
        "These probabilities are model estimates, not guarantees "
        "of customer behavior."
    )

# Limitations
st.divider()
st.header("5. Limitations")

st.write("""
- Predictions depend on the quality of customer information.
- The model may not correctly predict every customer.
- The dataset may not represent every bank or market.
- Predictions should support, not replace, business decisions.
- The model does not use call duration because it is only known
  after the marketing call.
""")
