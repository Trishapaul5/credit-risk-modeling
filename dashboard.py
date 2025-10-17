"""
Streamlit Dashboard for Credit Risk Prediction

This script creates an interactive web application that serves as a front-end
for the credit risk prediction API.
"""
import streamlit as st
import requests
import json
import pandas as pd

# --- Page Configuration ---
st.set_page_config(
    page_title="Credit Risk Assessment",
    page_icon="💳",
    layout="centered",
    initial_sidebar_state="auto"
)

# --- API URL ---
# This is the endpoint for your locally running Flask API
API_URL = "http://127.0.0.1:5000/predict"

# --- UI Styling ---
st.markdown("""
<style>
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
    }
    .stMetric {
        border: 1px solid #ddd;
        border-radius: 10px;
        padding: 15px;
        box-shadow: 0 4px 8px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)


# --- Application Header ---
st.title("💳 Credit Risk Assessment Dashboard")
st.markdown("Enter the applicant's details below to get a real-time risk prediction from our machine learning model.")


# --- Input Form for Loan Application ---
with st.form("loan_application_form"):
    st.subheader("Applicant Financial Information")
    
    # Create columns for a cleaner layout
    col1, col2 = st.columns(2)
    
    with col1:
        loan_amnt = st.slider("Loan Amount ($)", 1000, 40000, 15000, 500)
        annual_inc = st.number_input("Annual Income ($)", 10000, 1000000, 65000, 1000)
        int_rate = st.slider("Interest Rate (%)", 5.0, 30.0, 12.5, 0.1)
        emp_length = st.slider("Employment Length (Years)", 0, 10, 5, 1)

    with col2:
        dti = st.slider("Debt-to-Income Ratio (%)", 0.0, 50.0, 18.5, 0.1)
        credit_score = st.slider("Credit Score", 300, 850, 720, 5)
        home_ownership = st.selectbox("Home Ownership", ["MORTGAGE", "RENT", "OWN"])
        purpose = st.selectbox("Loan Purpose", ["debt_consolidation", "credit_card", "home_improvement", "other"])

    # Submit button for the form
    submitted = st.form_submit_button("Get Risk Assessment")


# --- API Request and Result Display ---
if submitted:
    # Prepare the data payload for the API
    payload = {
        "loan_amnt": loan_amnt,
        "int_rate": int_rate,
        "annual_inc": annual_inc,
        "dti": dti,
        "credit_score": credit_score,
        "emp_length": emp_length,
        "home_ownership": home_ownership,
        "purpose": purpose
    }

    # Display a spinner while waiting for the API response
    with st.spinner('Analyzing risk... Please wait.'):
        try:
            # Send the POST request to the API
            response = requests.post(API_URL, json=payload)
            response.raise_for_status() # Raise an exception for bad status codes (4xx or 5xx)
            
            # Convert the response to JSON
            prediction = response.json()
            
            st.subheader("Risk Assessment Report")

            # Define colors for risk grades
            risk_colors = {
                'A': 'green',
                'B': 'orange',
                'C': 'red',
                'D': 'darkred'
            }
            risk_color = risk_colors.get(prediction['risk_grade'], 'gray')
            
            # Display the main recommendation
            st.markdown(f"### Recommended Action: <span style='color:{risk_color};'>{prediction['recommended_action']}</span>", unsafe_allow_html=True)
            
            st.write("---")

            # Display key metrics in columns
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric(label="Risk Grade", value=prediction['risk_grade'])
            with col2:
                st.metric(label="Default Probability", value=f"{prediction['default_probability']:.2%}")
            with col3:
                st.metric(label="Expected Loss", value=f"${prediction['expected_loss']:,.2f}")
            
            # Display probability as a progress bar
            st.progress(prediction['default_probability'])

            # Show the full JSON response in an expander
            with st.expander("Show Full API Response"):
                st.json(prediction)

        except requests.exceptions.RequestException as e:
            st.error(f"Could not connect to the prediction API. Please ensure the API server is running at {API_URL}.")
            st.error(f"Error details: {e}")

# --- Instructions and Info ---
st.info("This dashboard interacts with a live Flask API to make predictions. Make sure the API server is running.")
