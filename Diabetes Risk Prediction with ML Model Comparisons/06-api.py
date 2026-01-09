import os  # Import OS utilities for environment variables and file paths
import json  # Import JSON for reading feature order file
from typing import Dict, Any, Optional, List  # Import type hints

import numpy as np  # Import numpy for array creation
import joblib  # Import joblib for model loading
from fastapi import FastAPI, HTTPException  # Import FastAPI framework
from pydantic import BaseModel, Field  # Import Pydantic for request/response schema validation

ARTIFACTS_DIR = os.getenv("ARTIFACTS_DIR", "artifacts")  # Load artifacts directory from env or default to "artifacts"
MODEL_PATH = os.path.join(ARTIFACTS_DIR, "best_model.joblib")  # Define full path to saved model
FEATURES_PATH = os.path.join(ARTIFACTS_DIR, "feature_cols.json")  # Define full path to feature order JSON

def load_artifacts() -> tuple:  # Function to load model, feature list, target column
    if not os.path.exists(MODEL_PATH):  # If model file missing
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}. Run hyperparameter.py first")  # Raise error
    if not os.path.exists(FEATURES_PATH):  # If feature order JSON missing
        raise FileNotFoundError(f"Feature cols not found: {FEATURES_PATH}. Run preprocessing.py first.")  # Raise error
    
    model = joblib.load(MODEL_PATH)  # Load model from file
    with open(FEATURES_PATH, "r", encoding="utf-8") as f:  # Open JSON
        payload = json.load(f)  # Read JSON content

    feature_cols = payload.get("feature_cols")  # Extract numeric feature column names
    target_col = payload.get("target_col", "Outcome")  # Extract target column or default

    if not feature_cols or not isinstance(feature_cols, list):  # Validate feature list
        raise ValueError("feature_cols.json does not contain a valid 'feature_cols' list.")  # Raise error
    
    return model, feature_cols, target_col  # Return loaded artifacts

MODEL, FEATURE_COLS, TARGET_COL = load_artifacts()  # Load once at startup so API runs fast

app = FastAPI(title="Diabetes Prediction API")  # Initialize FastAPI app

class PredictRequest(BaseModel):  # Request body schema
    features: Optional[Dict[str, float]] = Field(default=None, description="Feature dictionary keyed by feature name.")  # Dict input
    values: Optional[List[float]] = Field(default=None, description="Feature values in the exact order of feature_cols.json")  # List input

class PredictResponse(BaseModel):  # Response schema
    prediction: int  # Model output prediction class
    probability: Optional[float] = None  # Probability score if model supports it
    model_type: str  # Model class name
    used_feature_order: List[str]  # Feature order used for this prediction

@app.get("/healty")  # Health check endpoint
def health() -> Dict[str, Any]:  # Return API health status
    return {"status": "ok", "model_loaded": True, "n_features": len(FEATURE_COLS), "features_path": FEATURES_PATH, "model_path": MODEL_PATH}  # JSON status

def build_input_array(req: PredictRequest) -> np.ndarray:  # Convert input to numpy row
    if (req.features is None) == (req.values is None):  # If both null or both provided
        raise HTTPException(status_code=400, detail="Provide exactly one of 'features' or 'values'.")  # Reject
    
    if req.features is not None:  # If dict provided
        missing = [c for c in FEATURE_COLS if c not in req.features]  # Find missing features
        extra = [k for k in req.features.keys() if k not in FEATURE_COLS]  # Find unknown keys
        if missing: raise HTTPException(status_code=400, detail=f"Missing features: {missing}")  # Reject missing
        if extra: raise HTTPException(status_code=400, detail=f"Unknown features: {extra}")  # Reject unknown
        row = [req.features[c] for c in FEATURE_COLS]  # Build ordered row
        return np.array([row], dtype=float)  # Convert to 2D array
    
    if len(req.values) != len(FEATURE_COLS):  # If list length mismatch
        raise HTTPException(status_code=400, detail=f"'values' length must be {len(FEATURE_COLS)}")  # Reject list
    return np.array([req.values], dtype=float)  # Convert list to 2D row array

@app.post("/predict", response_model=PredictResponse)  # Prediction endpoint
def predict(req: PredictRequest) -> PredictResponse:  # Run prediction
    X = build_input_array(req)  # Build input row
    pred = MODEL.predict(X)  # Predict
    pred_int = int(pred[0])  # Convert to int
    
    prob = None  # Init prob
    if hasattr(MODEL, "predict_proba"):  # If model supports probability
        proba = MODEL.predict_proba(X)  # Get probabilities
        if proba.shape[1] >= 2: prob = float(proba[0, 1])  # Take class 1 probability
    
    return PredictResponse(prediction=pred_int, probability=prob, model_type=type(MODEL).__name__, used_feature_order=FEATURE_COLS)  # Return result
