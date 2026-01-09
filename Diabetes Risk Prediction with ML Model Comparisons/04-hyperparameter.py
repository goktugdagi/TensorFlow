import os  # OS utilities for directory and path operations
import json  # JSON for saving metadata
import joblib  # Joblib for saving/loading ML models
import pandas as pd  # Dataframe operations

from sklearn.model_selection import GridSearchCV, StratifiedKFold  # Import tuning + CV tools
from sklearn.pipeline import Pipeline  # Import pipeline to include scaler + model
from sklearn.preprocessing import StandardScaler  # StandardScaler for normalization inside pipeline

from sklearn.linear_model import LogisticRegression  # Logistic regression model
from sklearn.tree import DecisionTreeClassifier  # Decision tree model
from sklearn.neighbors import KNeighborsClassifier  # KNN model
from sklearn.svm import SVC  # Support Vector Classifier
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier  # Ensemble models

def get_search_spaces():  # Create list of models + param grids for tuning
    searches = []  # Initialize search space list

    lr_pipe = Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=5000))])  # LR with scaler
    lr_grid = {"model__C":[0.01,0.1,1,10], "model__penalty":["l2"], "model__solver":["lbfgs","liblinear"]}  # LR params
    searches.append(("LR", lr_pipe, lr_grid))  # Add LR search

    dt = DecisionTreeClassifier(random_state=42)  # DT without pipeline
    dt_grid = {"criterion":["gini","entropy","log_loss"], "max_depth":[None,5,10,20,30,40], "min_samples_split":[2,5,10], "min_samples_leaf":[1,2,4]}  # DT params
    searches.append(("DT", dt, dt_grid))  # Add DT search

    knn_pipe = Pipeline([("scaler", StandardScaler()), ("model", KNeighborsClassifier())])  # KNN with scaler
    knn_grid = {"model__n_neighbors":[3,5,7,9,11,15], "model__weights":["uniform","distance"], "model__p":[1,2]}  # KNN params
    searches.append(("KNN", knn_pipe, knn_grid))  # Add KNN search

    svm_pipe = Pipeline([("scaler", StandardScaler()), ("model", SVC(probability=True))])  # SVM with scaler
    svm_grid = {"model__C":[0.1,1,10], "model__kernel":["rbf","linear"], "model__gamma":["scale","auto"]}  # SVM params
    searches.append(("SVM", svm_pipe, svm_grid))  # Add SVM search

    ada = AdaBoostClassifier(random_state=42)  # AdaBoost
    ada_grid = {"n_estimators":[50,100,200], "learning_rate":[0.01,0.1,1.0]}  # AdaBoost params
    searches.append(("AdaB", ada, ada_grid))  # Add AdaBoost search

    gbm = GradientBoostingClassifier(random_state=42)  # GBM
    gbm_grid = {"n_estimators":[100,200], "learning_rate":[0.05,0.1,0.2], "max_depth":[2,3,4]}  # GBM params
    searches.append(("GBM", gbm, gbm_grid))  # Add GBM search

    rf = RandomForestClassifier(random_state=42)  # RF
    rf_grid = {"n_estimators":[200,500], "max_depth":[None,10,20], "min_samples_split":[2,5,10], "min_samples_leaf":[1,2,4]}  # RF params
    searches.append(("RF", rf, rf_grid))  # Add RF search

    return searches  # Return all

def main(artifacts_dir: str = "artifacts", target_col: str = "Outcome"):  # Main execution for tuning
    os.makedirs(artifacts_dir, exist_ok=True)  # Ensure artifacts directory exists

    train_path = os.path.join(artifacts_dir, "train_clean.csv")  # Path to training data
    if not os.path.exists(train_path):  # If missing
        raise FileNotFoundError(f"{train_path} not found. Run preprocessing.py first.")  # Raise error

    train_df = pd.read_csv(train_path)  # Load train data
    if target_col not in train_df.columns:  # If target column missing
        raise ValueError(f"Target column '{target_col}' not found in train_clean.csv")  # Raise error

    X_train = train_df.drop([target_col], axis=1)  # Features
    y_train = train_df[target_col]  # Labels

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)  # Create stratified 5 folds

    best_overall = {"model_name":None,"best_score":-1.0,"best_params":None,"best_estimator":None}  # Track best model

    for name, estimator, param_grid in get_search_spaces():  # Loop over all models
        print(f"\n===== GridSearch: {name} =====")  # Print model name
        gs = GridSearchCV(estimator=estimator, param_grid=param_grid, scoring="accuracy", cv=cv, n_jobs=-1)  # Init grid search
        gs.fit(X_train, y_train)  # Fit grid search

        print("Best CV score:", gs.best_score_)  # Print best fold score
        print("Best params:", gs.best_params_)  # Print best parameters

        if gs.best_score_ > best_overall["best_score"]:  # Compare scores
            best_overall["model_name"]=name  # Store model name
            best_overall["best_score"]=float(gs.best_score_)  # Store best score
            best_overall["best_params"]=gs.best_params_  # Store parameters
            best_overall["best_estimator"]=gs.best_estimator_  # Store estimator

    model_path = os.path.join(artifacts_dir, "best_model.joblib")  # Path to save model
    joblib.dump(best_overall["best_estimator"], model_path)  # Save best model

    meta = {"model_name":best_overall["model_name"],"best_cv_score":best_overall["best_score"],"best_params":best_overall["best_params"]}  # Meta info
    meta_path=os.path.join(artifacts_dir,"best_model_meta.json")  # Metadata path
    with open(meta_path,"w",encoding="utf-8") as f: json.dump(meta,f,indent=2)  # Save metadata

    print("\n===== BEST OVERALL =====")  # Print section
    print(meta)  # Show metadata
    print("Saved:\n -",model_path,"\n -",meta_path)  # Print saved paths

if __name__ == "__main__":  # If executed directly
    main()  # Run
