"""
train_models.py
───────────────
Credit Card Fraud Detection — Model Training Script
Run ONCE before launching the Streamlit app.

    python train_models.py

Outputs  →  models/ folder:
  *.pkl          saved best estimators
  encoders.pkl   label encoders for all categorical columns
  scaler.pkl     StandardScaler fitted on training data
  feature_names.pkl
  results.json   metrics & best hyperparams for every model
"""

import os
import pickle
import warnings
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report, confusion_matrix,
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
import xgboost as xgb

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
# FIX 1: Removed broken os.path.join(). Use a single clean path.
DATA_PATH  = r"E:\mca project\credit_card_fraud_detection\credit_card_fraud_realistic.csv"
MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

CATEGORICAL_COLS = [
    "merchant_category", "card_type", "transaction_channel",
    "location", "account_status",
]

# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 65)
print("   Credit Card Fraud Detection  —  Training Pipeline")
print("=" * 65)

# FIX 2: Use DATA_PATH variable (was hardcoded to the old balanced CSV)
df = pd.read_csv(DATA_PATH)
print(f"\n[✓] Dataset loaded  →  {df.shape[0]:,} rows  ×  {df.shape[1]} columns")
print(f"    Class balance  →  Fraud: {df['is_fraud'].sum():,}  |  "
      f"Legit: {(df['is_fraud']==0).sum():,}")

# ─────────────────────────────────────────────────────────────────────────────
# 2. PREPROCESSING & LABEL ENCODING
# ─────────────────────────────────────────────────────────────────────────────
print("\n[INFO] Label-encoding categorical columns …")

encoders: dict = {}
for col in CATEGORICAL_COLS:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    encoders[col] = le
    print(f"    '{col}'  →  classes: {list(le.classes_)}")

X = df.drop("is_fraud", axis=1)
y = df["is_fraud"]

# Train / Test split  (80 / 20, stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# StandardScaler — fit on train only; applied per-model when needed
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print(f"\n[✓] Train: {X_train.shape[0]:,} samples  |  Test: {X_test.shape[0]:,} samples")

# Persist preprocessing artefacts
with open(os.path.join(MODELS_DIR, "encoders.pkl"),      "wb") as f: pickle.dump(encoders, f)
with open(os.path.join(MODELS_DIR, "scaler.pkl"),        "wb") as f: pickle.dump(scaler, f)
with open(os.path.join(MODELS_DIR, "feature_names.pkl"), "wb") as f: pickle.dump(list(X.columns), f)
print("[✓] Encoders, scaler, feature names saved.")

# ─────────────────────────────────────────────────────────────────────────────
# 3. MODEL DEFINITIONS + HYPERPARAMETER GRIDS
# ─────────────────────────────────────────────────────────────────────────────
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# FIX 3: Dataset is imbalanced (~5.7% fraud) → use class_weight or scale_pos_weight
#         so models don't just predict "Legit" for everything.
fraud_count = (y_train == 1).sum()
legit_count = (y_train == 0).sum()
scale_pos = round(legit_count / fraud_count)   # for XGBoost
print(f"\n[INFO] class imbalance ratio (legit/fraud) ≈ {scale_pos}  →  applied to XGBoost")

#  (name,  estimator,  param_grid,  needs_scaling)
MODELS = [
    (
        "Logistic_Regression",
        # FIX 3a: class_weight='balanced' handles imbalance
        LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced"),
        {"C": [0.01, 0.1, 1, 10], "solver": ["lbfgs", "liblinear"]},
        True,
    ),
    (
        "Random_Forest",
        # FIX 3b: class_weight='balanced' for Random Forest
        RandomForestClassifier(random_state=42, class_weight="balanced"),
        {
            "n_estimators":      [100, 200],
            "max_depth":         [None, 10, 20],
            "min_samples_split": [2, 5],
            
        },
        False,
    ),
    (
        "Gradient_Boosting",
        GradientBoostingClassifier(random_state=42),
        {
            "n_estimators":  [100, 200],
            "learning_rate": [0.05, 0.1],
            "max_depth":     [3, 5],
        },
        False,
    ),
    (
        "XGBoost",
        # FIX 3c: scale_pos_weight handles imbalance in XGBoost
        # FIX 4:  Removed deprecated use_label_encoder=False parameter
        xgb.XGBClassifier(
            eval_metric="logloss",
            random_state=42,
            scale_pos_weight=scale_pos,
        ),
        {
            "n_estimators":  [100, 200],
            "learning_rate": [0.05, 0.1],
            "max_depth":     [3, 6],
            "subsample":     [0.8, 1.0],
        },
        False,
    ),
    (
        "KNN",
        KNeighborsClassifier(),
        {
            "n_neighbors": [3, 5, 7],
            "weights":     ["uniform", "distance"],
            "metric":      ["euclidean", "manhattan"],
        },
        True,
    ),
]

# ─────────────────────────────────────────────────────────────────────────────
# 4. TRAIN WITH GridSearchCV  (5-fold stratified CV)
# ─────────────────────────────────────────────────────────────────────────────
results: dict = {}

for name, estimator, param_grid, scaled in MODELS:
    print(f"\n{'─'*60}")
    print(f"  Training : {name.replace('_', ' ')}")
    print(f"{'─'*60}")

    X_tr = X_train_sc if scaled else X_train.values
    X_te = X_test_sc  if scaled else X_test.values

    # FIX 5: scoring="f1" is wrong for imbalanced data — it only scores the
    #         positive class (fraud). Use "f1_weighted" to account for both
    #         classes, or "roc_auc" which is threshold-independent.
    gs = GridSearchCV(
        estimator, param_grid,
        cv=cv, scoring="roc_auc",
        n_jobs=-1,
        verbose=0,
    )
    gs.fit(X_tr, y_train)

    best_model = gs.best_estimator_
    y_pred = best_model.predict(X_te)
    y_prob = (
        best_model.predict_proba(X_te)[:, 1]
        if hasattr(best_model, "predict_proba") else None
    )

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)   # FIX 6: added zero_division
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    auc  = roc_auc_score(y_test, y_prob) if y_prob is not None else None
    cm   = confusion_matrix(y_test, y_pred).tolist()
    cr   = classification_report(y_test, y_pred,
                                  target_names=["Legit", "Fraud"],
                                  zero_division=0)

    print(f"  Best Params  : {gs.best_params_}")
    print(f"  Accuracy     : {acc:.4f}")
    print(f"  Precision    : {prec:.4f}")
    print(f"  Recall       : {rec:.4f}")
    print(f"  F1-Score     : {f1:.4f}")
    if auc is not None:
        print(f"  ROC-AUC      : {auc:.4f}")
    print(f"\n{cr}")

    # Save best model to disk
    model_path = os.path.join(MODELS_DIR, f"{name}.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(best_model, f)

    results[name] = {
        "best_params":      gs.best_params_,
        "accuracy":         round(acc,  4),
        "precision":        round(prec, 4),
        "recall":           round(rec,  4),
        "f1_score":         round(f1,   4),
        "roc_auc":          round(auc,  4) if auc is not None else None,
        "confusion_matrix": cm,
        "scaled":           scaled,
    }

# ─────────────────────────────────────────────────────────────────────────────
# 5. SAVE RESULTS SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
results_path = os.path.join(MODELS_DIR, "results.json")
with open(results_path, "w") as f:
    json.dump(results, f, indent=2)

print("\n" + "=" * 65)
print("  All models trained and saved to  models/")
print("=" * 65)

# FIX 7: Best model ranked by roc_auc (consistent with GridSearchCV scoring)
best_name = max(results, key=lambda k: results[k]["roc_auc"] or 0)
print(f"\n  🏆 Best model by ROC-AUC : {best_name.replace('_', ' ')} "
      f"(AUC = {results[best_name]['roc_auc']})")
print("\n  ▶  Launch the app :  streamlit run app.py\n")