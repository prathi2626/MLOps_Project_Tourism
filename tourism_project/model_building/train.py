import json
import os

import joblib
import mlflow
import pandas as pd
import xgboost as xgb
from mlflow.models import infer_signature
from sklearn.compose import make_column_transformer
from sklearn.metrics import classification_report
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Load the splits written by prep.py
Xtrain = pd.read_csv("Xtrain.csv")
Xtest = pd.read_csv("Xtest.csv")
ytrain = pd.read_csv("ytrain.csv").iloc[:, 0]
ytest = pd.read_csv("ytest.csv").iloc[:, 0]

# Column groups
cat_cols = ["TypeofContact", "Occupation", "Gender", "ProductPitched",
            "MaritalStatus", "Designation"]
num_cols = [c for c in Xtrain.columns if c not in cat_cols]

preprocessor = make_column_transformer(
    (OneHotEncoder(handle_unknown="ignore"), cat_cols),
    (StandardScaler(), num_cols),
)

# Class imbalance: non-buyers / buyers in the training set
class_weight = (ytrain == 0).sum() / (ytrain == 1).sum()

xgb_model = xgb.XGBClassifier(
    scale_pos_weight=class_weight, random_state=42, eval_metric="logloss"
)
model_pipeline = make_pipeline(preprocessor, xgb_model)

# Hyperparameter grid (8 combinations)
param_grid = {
    "xgbclassifier__n_estimators": [100, 200],
    "xgbclassifier__max_depth": [3, 5],
    "xgbclassifier__learning_rate": [0.05, 0.1],
}

# Decision threshold on predicted probability, as in the template
classification_threshold = 0.45


def report_at_threshold(model, X, y):
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= classification_threshold).astype(int)
    return classification_report(y, pred, output_dict=True), proba


mlflow.set_experiment("tourism-wellness-package")

with mlflow.start_run(run_name="xgb_grid_search"):
    grid_search = GridSearchCV(model_pipeline, param_grid, cv=5, scoring="f1", n_jobs=-1)
    grid_search.fit(Xtrain, ytrain)

    # Log every grid combination as a nested child run
    results = grid_search.cv_results_
    for i in range(len(results["params"])):
        with mlflow.start_run(nested=True):
            mlflow.log_params(results["params"][i])
            mlflow.log_metric("mean_cv_f1", results["mean_test_score"][i])
            mlflow.log_metric("std_cv_f1", results["std_test_score"][i])

    # Log the winning settings in the parent run
    mlflow.log_params(grid_search.best_params_)
    mlflow.log_param("classification_threshold", classification_threshold)

    best_model = grid_search.best_estimator_

    # Evaluate on train and test at the chosen threshold
    train_report, _ = report_at_threshold(best_model, Xtrain, ytrain)
    test_report, test_proba = report_at_threshold(best_model, Xtest, ytest)

    from sklearn.metrics import roc_auc_score
    metrics = {
        "train_accuracy": train_report["accuracy"],
        "train_precision": train_report["1"]["precision"],
        "train_recall": train_report["1"]["recall"],
        "train_f1": train_report["1"]["f1-score"],
        "test_accuracy": test_report["accuracy"],
        "test_precision": test_report["1"]["precision"],
        "test_recall": test_report["1"]["recall"],
        "test_f1": test_report["1"]["f1-score"],
        "test_roc_auc": roc_auc_score(ytest, test_proba),
        "cv_best_f1": grid_search.best_score_,
    }
    mlflow.log_metrics(metrics)

    # Log the model with a signature so MLflow knows its input schema
    signature = infer_signature(Xtrain, best_model.predict(Xtrain))
    mlflow.sklearn.log_model(best_model, name="model", signature=signature)

    print("Best params:", grid_search.best_params_)
    print("Metrics:", json.dumps(metrics, indent=2, default=float))
    print(classification_report(ytest, (test_proba >= classification_threshold).astype(int)))

# Save the model and threshold together so the app uses the same cutoff
os.makedirs("tourism_project/deployment", exist_ok=True)
joblib.dump(best_model, "tourism_project/deployment/best_tourism_model.joblib")
with open("tourism_project/deployment/threshold.json", "w") as f:
    json.dump({"classification_threshold": classification_threshold}, f)

print("Saved model to tourism_project/deployment/best_tourism_model.joblib")
print("Saved threshold to tourism_project/deployment/threshold.json")
