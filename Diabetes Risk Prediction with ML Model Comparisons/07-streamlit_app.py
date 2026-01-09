import os  # Import OS module for env variables and paths
import json  # Import JSON module to read feature column order
import requests  # Import requests to send HTTP calls to FastAPI
import streamlit as st  # Import Streamlit framework for UI

ARTIFACTS_DIR = os.getenv("ARTIFACTS_DIR", "artifacts")  # Load artifacts directory or default
FEATURES_PATH = os.path.join(ARTIFACTS_DIR, "feature_cols.json")  # Path to JSON storing feature order
DEFAULT_API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")  # Default API base URL

def load_feature_cols():  # Function to load feature columns
    if not os.path.exists(FEATURES_PATH):  # If file missing
        st.error(f"Missing {FEATURES_PATH}. Run preprocessing.py first.")  # Show error
        st.stop()  # Stop execution
    
    with open(FEATURES_PATH, "r", encoding="utf-8") as f:  # Open JSON file
        payload = json.load(f)  # Load JSON

    feature_cols = payload.get("feature_cols")  # Extract feature list
    if not feature_cols:  # If missing
        st.error("feature_cols.json does not contain 'feature_cols'.")  # Error
        st.stop()  # Stop

    return feature_cols  # Return list

st.set_page_config(page_title="Diabetes Prediction", layout="centered")  # Configure page
st.title("Diabetes Prediction Demo (Streamlit + FastAPI)")  # Set app title

api_url = st.text_input("FastAPI Base URL", value=DEFAULT_API_URL)  # Input box for API URL
feature_cols = load_feature_cols()  # Load numeric feature column order

st.subheader("Input Features")  # Subtitle for feature input

with st.form("predict_form"):  # Create form for prediction
    features = {}  # Initialize input dict
    for col in feature_cols:  # For each feature
        features[col] = st.number_input(col, value=0.0, step=1.0)  # Numeric input widget

    submitted = st.form_submit_button("Predict")  # Predict button

if submitted:  # When predict button pressed
    try:
        payload = {"features": features}  # Build JSON payload
        resp = requests.post(f"{api_url}/predict", json=payload, timeout=10)  # Send to FastAPI
        
        if resp.status_code != 200:  # If error
            st.error(f"API Error {resp.status_code}: {resp.text}")  # Show error
            st.stop()  # Stop
        
        data = resp.json()  # Read JSON response
        pred = data.get("prediction")  # Extract prediction
        prob = data.get("probability")  # Extract probability

        st.success(f"Prediction: {pred}  (1=Diabetes, 0=No Diabetes)")  # Show prediction
        if prob is not None:  # If probability exists
            st.write(f"Probability (class=1): {prob:.4f}")  # Show probability

        st.caption(f"Model type: {data.get('model_type')}")  # Show model name
    except requests.exceptions.RequestException as e:  # If request fails
        st.error(f"Request failed: {e}")  # Show error
