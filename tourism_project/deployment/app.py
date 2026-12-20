
from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_tourism_model.joblib"
THRESHOLD_PATH = BASE_DIR / "threshold.json"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_resource
def load_threshold():
    with open(THRESHOLD_PATH) as f:
        return json.load(f)["classification_threshold"]


model = load_model()
threshold = load_threshold()

st.title("Wellness Tourism Package: Purchase Predictor")
st.write("Enter the customer details to estimate whether they will buy the package.")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=18, max_value=70, value=37)
    city_tier = st.selectbox("City tier", [1, 2, 3])
    occupation = st.selectbox("Occupation", ["Salaried", "Free Lancer", "Small Business", "Large Business"])
    gender = st.selectbox("Gender", ["Male", "Female"])
    marital_status = st.selectbox("Marital status", ["Single", "Married", "Divorced"])
    designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
    monthly_income = st.number_input("Monthly income", min_value=0.0, value=23000.0, step=500.0)
    num_trips = st.number_input("Trips per year", min_value=0.0, max_value=30.0, value=3.0)
    passport = st.selectbox("Has passport", [0, 1], format_func=lambda x: "Yes" if x else "No")
    own_car = st.selectbox("Owns car", [0, 1], format_func=lambda x: "Yes" if x else "No")

with col2:
    type_of_contact = st.selectbox("Type of contact", ["Company Invited", "Self Enquiry"])
    product_pitched = st.selectbox("Product pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])
    duration_of_pitch = st.number_input("Duration of pitch (minutes)", min_value=0.0, value=15.0)
    num_followups = st.number_input("Number of follow-ups", min_value=0.0, max_value=10.0, value=4.0)
    pitch_score = st.slider("Pitch satisfaction score", 1, 5, 3)
    preferred_star = st.selectbox("Preferred property star", [3, 4, 5])
    num_persons = st.number_input("Number of persons visiting", min_value=1, max_value=10, value=3)
    num_children = st.number_input("Number of children visiting (under 5)", min_value=0, max_value=5, value=1)

if st.button("Predict"):
    # Column names must match the training features exactly
    input_df = pd.DataFrame([{
        "Age": age,
        "TypeofContact": type_of_contact,
        "CityTier": city_tier,
        "DurationOfPitch": duration_of_pitch,
        "Occupation": occupation,
        "Gender": gender,
        "NumberOfPersonVisiting": num_persons,
        "NumberOfFollowups": num_followups,
        "ProductPitched": product_pitched,
        "PreferredPropertyStar": preferred_star,
        "MaritalStatus": marital_status,
        "NumberOfTrips": num_trips,
        "Passport": passport,
        "PitchSatisfactionScore": pitch_score,
        "OwnCar": own_car,
        "NumberOfChildrenVisiting": num_children,
        "Designation": designation,
        "MonthlyIncome": monthly_income,
    }])

    probability = model.predict_proba(input_df)[:, 1][0]
    prediction = int(probability >= threshold)

    st.subheader("Result")
    st.metric("Probability of purchase", f"{probability:.1%}")
    st.caption(f"Decision threshold: {threshold}")

    if prediction == 1:
        st.success("This customer is likely to purchase the Wellness Tourism Package.")
    else:
        st.info("This customer is unlikely to purchase the Wellness Tourism Package.")
