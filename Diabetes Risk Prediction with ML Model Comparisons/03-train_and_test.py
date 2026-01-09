import os  # Import os for file path operations
import numpy as np  # Import numpy for numerical processing
import pandas as pd  # Import pandas for dataframe handling
import matplotlib.pyplot as plt  # Import plotting library
import seaborn as sns  # Import seaborn for boxplot visualization

from sklearn.model_selection import KFold, cross_val_score  # Import CV utilities
from sklearn.pipeline import Pipeline  # Import pipeline to wrap scaler+model
from sklearn.preprocessing import StandardScaler  # Import standard scaler for normalization

from sklearn.linear_model import LogisticRegression  # Import logistic regression classifier
from sklearn.tree import DecisionTreeClassifier  # Import decision tree classifier
from sklearn.neighbors import KNeighborsClassifier  # Import KNN classifier
from sklearn.naive_bayes import GaussianNB  # Import Naive Bayes classifier
from sklearn.svm import SVC  # Import SVM classifier
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier  # Import ensemble models

def get_base_models():  # Function to return list of base models
    models = []  # Initialize list

    models.append(("LR", Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=2000))])))  # Scaled LR
    models.append(("KNN", Pipeline([("scaler", StandardScaler()), ("model", KNeighborsClassifier())])))  # Scaled KNN
    models.append(("SVM", Pipeline([("scaler", StandardScaler()), ("model", SVC())])))  # Scaled SVM

    models.append(("DT", DecisionTreeClassifier(random_state=42)))  # Decision Tree (no scaling)
    models.append(("NB", GaussianNB()))  # Naive Bayes
    models.append(("AdaB", AdaBoostClassifier(random_state=42)))  # AdaBoost
    models.append(("GBM", GradientBoostingClassifier(random_state=42)))  # Gradient Boosting
    models.append(("RF", RandomForestClassifier(random_state=42)))  # Random Forest

    return models  # Return model list

def base_model_training(X_train, y_train, models, n_splits=10, random_state=42):  # Train base models using CV
    results = []  # Store CV results
    names = []  # Store model names
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)  # Create 10-fold CV

    for name, model in models:  # Iterate models
        cv_results = cross_val_score(model, X_train, y_train, cv=kfold, scoring="accuracy")  # Evaluate accuracy
        results.append(cv_results)  # Append results
        names.append(name)  # Append model name
        print(f"{name}: accuracy mean={cv_results.mean():.4f}, std={cv_results.std():.4f}")  # Print score

    return names, results  # Return names and CV score arrays

def plot_box(names, results):  # Boxplot CV accuracy distribution
    df_plot = pd.DataFrame({names[i]: results[i] for i in range(len(names))})  # Create df from results
    plt.figure(figsize=(12, 8))  # Create figure
    sns.boxplot(data=df_plot)  # Plot boxplot
    plt.title("Model Accuracy (CV)")  # Set title
    plt.ylabel("Accuracy")  # Y-axis label
    plt.tight_layout()  # Adjust layout
    plt.show()  # Show plot

def main(artifacts_dir: str = "artifacts", target_col: str = "Outcome"):  # Main execution
    train_path = os.path.join(artifacts_dir, "train_clean.csv")  # Path to train file
    if not os.path.exists(train_path):  # If file missing
        raise FileNotFoundError(f"{train_path} not found. Run preprocessing.py first")  # Raise error
    
    train_df = pd.read_csv(train_path)  # Load train cleaned data
    if target_col not in train_df.columns:  # If target missing
        raise ValueError(f"Target column '{target_col}' not found in train_clean.csv")  # Raise error
    
    X_train = train_df.drop([target_col], axis=1)  # Features
    y_train = train_df[target_col]  # Target labels

    models = get_base_models()  # Get base models
    names, results = base_model_training(X_train, y_train, models)  # Train with CV
    plot_box(names, results)  # Plot CV distribution

if __name__ == "__main__":  # If run directly
    main()  # Execute
