import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score, roc_auc_score
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import xgboost as xgb

# Load the splits written by prep.py
Xtrain = pd.read_csv("Xtrain.csv")
Xtest = pd.read_csv("Xtest.csv")
ytrain = pd.read_csv("ytrain.csv").iloc[:, 0]
ytest = pd.read_csv("ytest.csv").iloc[:, 0]

# Check the class balance
print("Class share in training set:")
print(ytrain.value_counts(normalize=True).round(3).to_string())
print()

cat_cols = ["TypeofContact", "Occupation", "Gender", "ProductPitched",
            "MaritalStatus", "Designation"]
num_cols = [c for c in Xtrain.columns if c not in cat_cols]

preprocessor = make_column_transformer(
    (OneHotEncoder(handle_unknown="ignore"), cat_cols),
    (StandardScaler(), num_cols),
)

neg, pos = (ytrain == 0).sum(), (ytrain == 1).sum()

models = {
    "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "RandomForest": RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=42),
    "XGBoost": xgb.XGBClassifier(
        random_state=42, eval_metric="logloss", scale_pos_weight=neg / pos),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rows = []

for name, clf in models.items():
    pipe = make_pipeline(preprocessor, clf)

    # Cross-validated F1 on the training set
    cv_f1 = cross_val_score(pipe, Xtrain, ytrain, cv=cv, scoring="f1", n_jobs=-1).mean()

    # Fit on full training set, evaluate on the held-out test set
    pipe.fit(Xtrain, ytrain)
    y_pred = pipe.predict(Xtest)
    y_proba = pipe.predict_proba(Xtest)[:, 1]

    rows.append({
        "model": name,
        "cv_f1": round(cv_f1, 3),
        "test_f1": round(f1_score(ytest, y_pred), 3),
        "test_recall": round(recall_score(ytest, y_pred), 3),
        "test_roc_auc": round(roc_auc_score(ytest, y_proba), 3),
    })

results = pd.DataFrame(rows).sort_values("cv_f1", ascending=False)
print(results.to_string(index=False))
print(f"\nBest model by CV F1: {results.iloc[0]['model']}")
