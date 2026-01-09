import os  # Import OS module for file and directory operations
import json  # Import JSON module to read/write JSON files
import numpy as np  # Import numpy for numerical array operations
import pandas as pd  # Import pandas for dataframe operations
from typing import Dict, List, Tuple, Optional  # Import type hints for static analysis
from sklearn.model_selection import train_test_split  # Import function to split data into train/test sets

def iqr_outlier_process(  # Define a single function to compute and apply IQR outlier handling
        train_df: pd.DataFrame,  # Training dataframe input
        test_df: pd.DataFrame,  # Test dataframe input
        target_col: str = "Outcome",  # Target column name to exclude from features
        feature_cols: Optional[List[str]] = None,  # Optional manual feature list, not used since auto infer is desired
        train_action: str = "drop",  # Action for train outliers: drop rows
        test_action: str = "clip",  # Action for test outliers: clip values
        k: float = 1.5,  # IQR multiplier
        quantile: float = 0.25  # Quantile range for Q1 and Q3
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Dict[str, float]], list[str]]:  # Return cleaned train, cleaned test, bounds, features

    if feature_cols is None:  # If feature list is not given
        numeric_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()  # Auto detect numeric columns
        feature_cols = [c for c in numeric_cols if c != target_col]  # Remove target column from feature list
        if not feature_cols:  # If feature list is empty
            raise ValueError("No numeric feature columns found to process.")  # Raise error

    bounds: Dict[str, Dict[str, float]] = {}  # Initialize bounds dictionary
    for col in feature_cols:  # For each numeric feature column
        q1 = train_df[col].quantile(quantile)  # Compute 1st quartile
        q3 = train_df[col].quantile(1 - quantile)  # Compute 3rd quartile
        iqr = q3 - q1  # Compute IQR range
        lower = float(q1 - k * iqr)  # Compute lower bound
        upper = float(q3 + k * iqr)  # Compute upper bound
        bounds[col] = {"lower": lower, "upper": upper}  # Store bounds

    def _apply_action(df: pd.DataFrame, action: str) -> pd.DataFrame:  # Inner function to apply drop/clip/none
        if action not in {"drop", "clip", "none"}:  # If invalid action
            raise ValueError("action must be one of: 'drop', 'clip', 'none'.")  # Raise error
        
        if action == "none":  # If no action
            return df.copy()  # Return copy unchanged
        
        if action == "clip":  # If clip action
            out = df.copy()  # Copy dataframe
            for col in feature_cols:  # For each feature column
                out[col] = out[col].clip(bounds[col]["lower"], bounds[col]["upper"])  # Clip to bounds
            return out  # Return clipped
        
        mask = np.ones(len(df), dtype=bool)  # Initialize boolean mask
        for col in feature_cols:  # For each feature column
            lb = bounds[col]["lower"]  # Get lower bound
            ub = bounds[col]["upper"]  # Get upper bound
            mask &= (df[col] >= lb) & (df[col] <= ub)  # Filter mask
        return df.loc[mask].copy()  # Return filtered

    train_clean = _apply_action(train_df, train_action).reset_index(drop=True)  # Clean train data
    test_clean = _apply_action(test_df, test_action).reset_index(drop=True)  # Clean test data

    return train_clean, test_clean, bounds, feature_cols  # Return results

def main(  # Define main execution function
    csv_path: str = "diabetes.csv",  # Default CSV input path
    artifacts_dir: str = "artifacts",  # Directory to store outputs
    test_size: float = 0.25,  # Train-test split ratio
    random_state: int=42,  # Seed for reproducibility
    target_col: str = "Outcome"  # Target column name
) -> None:
    os.makedirs(artifacts_dir, exist_ok=True)  # Create artifacts directory if not exists

    df = pd.read_csv(csv_path)  # Load diabetes dataset
    if target_col not in df.columns:  # Check if target column exists
        raise ValueError(f"Target column '{target_col}' not found in dataset")  # Raise error
    
    X = df.drop([target_col], axis=1)  # Drop target column to get features
    y = df[target_col]  # Store target labels

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)  # Split data

    train_df = X_train.copy()  # Copy training data
    train_df[target_col] = y_train.values  # Add target column to train copy

    test_df = X_test.copy()  # Copy test data
    test_df[target_col] = y_test.values  # Add target column to test copy

    train_df_clean, test_df_clean, bounds, feature_cols  = iqr_outlier_process(  # Process outliers
        train_df=train_df,  # Train input
        test_df=test_df,  # Test input
        target_col=target_col,  # Target column
        feature_cols=None,  # Auto infer features
        train_action="drop",  # Drop train outliers
        test_action="clip",  # Clip test outliers
        k=1.5,  # IQR multiplier
        quantile= 0.25  # Quartile setting
    )

    ordered_cols = feature_cols + [target_col]  # Enforce feature order then target
    train_df_clean = train_df_clean[ordered_cols]  # Apply order to train cleaned
    test_df_clean = test_df_clean[ordered_cols]  # Apply order to test cleaned

    train_path = os.path.join(artifacts_dir, "train_clean.csv")  # Path for train output
    test_path = os.path.join(artifacts_dir, "test_clean.csv")  # Path for test output
    train_df_clean.to_csv(train_path, index=False)  # Save train cleaned
    test_df_clean.to_csv(test_path, index=False)  # Save test cleaned

    bounds_path = os.path.join(artifacts_dir, "iqr_bounds.json")  # Path for bounds JSON
    with open(bounds_path, "w", encoding="utf-8") as f:  # Open file for writing
        json.dump(bounds, f, indent=2)  # Save IQR bounds
    
    cols_path = os.path.join(artifacts_dir, "feature_cols.json")  # Path for feature column order JSON
    with open(cols_path, "w", encoding="utf-8") as f:  # Open file for writing
        json.dump({"feature_cols": feature_cols, "target_col": target_col}, f, indent=2)  # Save feature order
    
    print("Saved")  # Notify saved
    print(" -", train_path, "shape:", train_df_clean.shape)  # Print saved train shape
    print(" -", test_path, "shape:", test_df_clean.shape)  # Print saved test shape
    print(" -", bounds_path)  # Print bounds path
    print(" -", cols_path)  # Print feature order path
    print("\nInferred numeric feature columns:", feature_cols)  # Print inferred feature list


if __name__ == "__main__":  # If executed directly
    main()  # Run main
