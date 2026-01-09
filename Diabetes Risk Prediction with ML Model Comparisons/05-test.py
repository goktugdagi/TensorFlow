import os  # Import OS utilities for file path operations
import json  # Import JSON for reading saved feature order file
import joblib  # Import joblib to load the tuned model
import numpy as np  # Import numpy for array operations
import pandas as pd  # Import pandas to read test dataset

from sklearn.metrics import classification_report, confusion_matrix, accuracy_score  # Import evaluation metrics

def load_feature_cols(artifacts_dir: str):  # Load stored feature column order and target column name
    cols_path = os.path.join(artifacts_dir, "feature_cols.json")  # Path to JSON storing feature list
    if not os.path.exists(cols_path):  # If JSON file not found
        raise FileNotFoundError(f"{cols_path} not found. Run preprocessing.py first.")  # Raise error
    with open(cols_path, "r", encoding="utf-8") as f:  # Open JSON file
        payload = json.load(f)  # Load JSON content
    return payload["feature_cols"], payload.get("target_col", "Outcome")  # Return feature list and target col

def main(artifacts_dir: str = "artifacts"):  # Main execution function
    test_path = os.path.join(artifacts_dir, "test_clean.csv")  # Path to cleaned test CSV
    model_path = os.path.join(artifacts_dir, "best_model.joblib")  # Path to tuned best model

    if not os.path.exists(test_path):  # If test CSV missing
        raise FileNotFoundError(f"{test_path} not found. Run preprocessing.py first.")  # Raise error
    if not os.path.exists(model_path):  # If model missing
        raise FileNotFoundError(f"{model_path} not found. Run hyperparameter.py first.")  # Raise error

    feature_cols, target_col = load_feature_cols(artifacts_dir)  # Load feature order list

    test_df = pd.read_csv(test_path)  # Read test data
    missing_cols = [c for c in feature_cols + [target_col] if c not in test_df.columns]  # Check missing columns
    if missing_cols:  # If any columns missing
        raise ValueError(f"Missing columns in test_clean.csv: {missing_cols}")  # Raise error

    X_test = test_df[feature_cols].copy()  # Extract test features using trained column order
    y_test = test_df[target_col].copy()  # Extract labels

    model = joblib.load(model_path)  # Load tuned model
    y_pred = model.predict(X_test)  # Predict on test data

    print("===== TEST RESULTS =====")  # Print header
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")  # Print accuracy score
    print("\nConfusion Matrix:")  # Print header for confusion matrix
    print(confusion_matrix(y_test, y_pred))  # Print confusion matrix
    print("\nClassification Report:")  # Print header
    print(classification_report(y_test, y_pred))  # Print detailed classification metrics

    # Example single-sample prediction
    sample_input = {col: 0.0 for col in feature_cols}  # Create default sample input dictionary
    sample_input.update({"Pregnancies": 6, "Glucose": 149, "BloodPressure": 72, "SkinThickness": 35, "Insulin": 0, "BMI": 34.6, "DiabetesPedigreeFunction": 0.627, "Age": 51})  # Update example values
    new_data = np.array([[sample_input[c] for c in feature_cols]], dtype=float)  # Build row array following feature order
    new_pred = model.predict(new_data)  # Predict for the single sample
    print("\nNew prediction for sample:", new_pred)  # Print single sample prediction result

if __name__ == "__main__":  # If run directly
    main()  # Execute main function
