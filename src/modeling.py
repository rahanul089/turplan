"""
PHASE 4: PREDICTIVE MODELING
PHASE 5: FEATURE IMPORTANCE ANALYSIS
=====================================
Trains classification models (would_recommend) and regression models
(rating prediction), evaluates with cross-validation, and extracts
feature importance from the Random Forest models.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import json
import pickle
import os

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, KFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    classification_report, confusion_matrix,
    mean_squared_error, r2_score, mean_absolute_error,
)
from xgboost import XGBClassifier

FIG_DIR = "../outputs/figures"
MODEL_DIR = "../outputs/models"
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

RANDOM_STATE = 42

# Columns that are identifiers, free text, or leakage-prone and must be
# dropped before modeling (raw text was already converted to engineered
# numeric features in preprocessing.py).
DROP_COLS = [
    "user_id", "name_user", "hotel_name", "review_date", "review_date_parsed",
    "liked_most", "bad_thing", "suggestion", "hotel_review",
]

CATEGORICAL_COLS = [
    "visited_season", "home_city", "persona", "preferred_categories",
    "preferred_budget", "travel_companion", "stayed_in_hotel",
    "accommodation_type", "age_group", "trip_duration_bucket",
]


def build_model_matrix(df: pd.DataFrame):
    """Prepares X (features) for both classification and regression tasks."""
    from preprocessing import encode_categoricals

    model_df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    model_df, encoding_report = encode_categoricals(model_df, CATEGORICAL_COLS)

    return model_df, encoding_report


def get_feature_target_splits(model_df: pd.DataFrame):
    """Separates classification target (would_recommend) and regression target (rating)."""
    y_class_raw = model_df["would_recommend"]
    y_reg = model_df["rating"]

    # destination_id kept as a numeric feature (weak identifier signal is fine here
    # given only ~35 destinations repeat across many reviews — acts like a location code)
    X = model_df.drop(columns=["would_recommend", "rating"])
    X = X.select_dtypes(include=[np.number, "bool"]).astype(float)

    le = LabelEncoder()
    y_class = le.fit_transform(y_class_raw)

    return X, y_class, y_reg, le


# ------------------------------------------------------------------
# PHASE 4a: CLASSIFICATION — Would Recommend (Yes/Maybe/No)
# ------------------------------------------------------------------

def train_classification_models(X, y, class_names):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
        ),
        "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=8, random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, max_depth=3, random_state=RANDOM_STATE),
        "XGBoost": XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            eval_metric="mlogloss", random_state=RANDOM_STATE, verbosity=0
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = {}
    fitted_models = {}
    confusion_matrices = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        cv_scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")

        report = classification_report(
            y_test, preds, target_names=[str(c) for c in class_names],
            output_dict=True, zero_division=0
        )

        results[name] = {
            "test_accuracy": accuracy_score(y_test, preds),
            "test_f1_weighted": f1_score(y_test, preds, average="weighted", zero_division=0),
            "test_precision_weighted": precision_score(y_test, preds, average="weighted", zero_division=0),
            "test_recall_weighted": recall_score(y_test, preds, average="weighted", zero_division=0),
            "cv_accuracy_mean": cv_scores.mean(),
            "cv_accuracy_std": cv_scores.std(),
            "cv_scores_per_fold": cv_scores.tolist(),
            "classification_report": report,
        }
        fitted_models[name] = model
        confusion_matrices[name] = confusion_matrix(y_test, preds)

    return fitted_models, results, confusion_matrices, (X_train, X_test, y_train, y_test)


def plot_confusion_matrices(confusion_matrices, class_names):
    fig, axes = plt.subplots(1, len(confusion_matrices), figsize=(5 * len(confusion_matrices), 4.5))
    for ax, (name, cm) in zip(axes, confusion_matrices.items()):
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=class_names, yticklabels=class_names, cbar=False)
        ax.set_title(name, fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.suptitle("Confusion Matrices — Would-Recommend Classification", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/09_confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_classification_comparison(results):
    metrics = ["test_accuracy", "test_f1_weighted", "cv_accuracy_mean"]
    labels = ["Test Accuracy", "Test F1 (weighted)", "CV Accuracy (mean)"]
    models = list(results.keys())

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(models))
    width = 0.25
    colors = ["#1B4332", "#40916C", "#95D5B2"]

    for i, (metric, label) in enumerate(zip(metrics, labels)):
        values = [results[m][metric] for m in models]
        bars = ax.bar(x + i * width, values, width, label=label, color=colors[i])
        for b, v in zip(bars, values):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)

    ax.set_xticks(x + width)
    ax.set_xticklabels(models, rotation=10)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Classification Model Comparison", fontsize=13, fontweight="bold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/10_classification_model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------
# PHASE 4b: REGRESSION — Rating Prediction (1-5)
# ------------------------------------------------------------------

def train_regression_models(X, y):
    # rating_vs_destination_avg is derived directly from rating -> leakage, drop it
    X_reg = X.drop(columns=[c for c in ["rating_vs_destination_avg"] if c in X.columns])

    X_train, X_test, y_train, y_test = train_test_split(
        X_reg, y, test_size=0.2, random_state=RANDOM_STATE
    )

    models = {
        "Random Forest Regressor": RandomForestRegressor(n_estimators=300, max_depth=8, random_state=RANDOM_STATE),
        "Gradient Boosting Regressor": GradientBoostingRegressor(n_estimators=200, max_depth=3, random_state=RANDOM_STATE),
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = {}
    fitted_models = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        cv_rmse = -cross_val_score(model, X_reg, y, cv=cv, scoring="neg_root_mean_squared_error")
        cv_r2 = cross_val_score(model, X_reg, y, cv=cv, scoring="r2")

        results[name] = {
            "test_rmse": float(np.sqrt(mean_squared_error(y_test, preds))),
            "test_mae": float(mean_absolute_error(y_test, preds)),
            "test_r2": float(r2_score(y_test, preds)),
            "cv_rmse_mean": float(cv_rmse.mean()),
            "cv_rmse_std": float(cv_rmse.std()),
            "cv_r2_mean": float(cv_r2.mean()),
            "cv_r2_std": float(cv_r2.std()),
        }
        fitted_models[name] = model

    return fitted_models, results, X_reg, (X_train, X_test, y_train, y_test)


def plot_regression_comparison(results):
    models = list(results.keys())
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    rmse_vals = [results[m]["test_rmse"] for m in models]
    r2_vals = [results[m]["test_r2"] for m in models]

    axes[0].bar(models, rmse_vals, color=["#1B4332", "#40916C"])
    axes[0].set_title("Test RMSE (lower is better)", fontweight="bold")
    axes[0].set_ylabel("RMSE")
    for i, v in enumerate(rmse_vals):
        axes[0].text(i, v + 0.01, f"{v:.3f}", ha="center")

    axes[1].bar(models, r2_vals, color=["#1B4332", "#40916C"])
    axes[1].set_title("Test R² (higher is better)", fontweight="bold")
    axes[1].set_ylabel("R²")
    for i, v in enumerate(r2_vals):
        axes[1].text(i, v + 0.01, f"{v:.3f}", ha="center")

    fig.suptitle("Regression Model Comparison — Rating Prediction", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/11_regression_model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------
# PHASE 5: FEATURE IMPORTANCE
# ------------------------------------------------------------------

def plot_feature_importance(model, feature_names, title, filename, top_n=20):
    importances = model.feature_importances_
    idx = np.argsort(importances)[::-1][:top_n]
    top_features = [feature_names[i] for i in idx]
    top_importances = importances[idx]

    fig, ax = plt.subplots(figsize=(9, 8))
    sns.barplot(x=top_importances[::-1], y=top_features[::-1], color="#2D6A4F", ax=ax)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/{filename}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return list(zip(top_features, top_importances.tolist()))


def save_models(fitted_class_models, fitted_reg_models, label_encoder):
    for name, model in fitted_class_models.items():
        fname = name.lower().replace(" ", "_")
        with open(f"{MODEL_DIR}/classifier_{fname}.pkl", "wb") as f:
            pickle.dump(model, f)
    for name, model in fitted_reg_models.items():
        fname = name.lower().replace(" ", "_")
        with open(f"{MODEL_DIR}/regressor_{fname}.pkl", "wb") as f:
            pickle.dump(model, f)
    with open(f"{MODEL_DIR}/would_recommend_label_encoder.pkl", "wb") as f:
        pickle.dump(label_encoder, f)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from preprocessing import preprocess_pipeline

    _, clean_df = preprocess_pipeline("../data/tourism_reviews.csv")
    model_df, encoding_report = build_model_matrix(clean_df)
    X, y_class, y_reg, le = get_feature_target_splits(model_df)

    print("Feature matrix shape:", X.shape)
    print("Classes:", le.classes_)

    fitted_class_models, class_results, cms, class_splits = train_classification_models(X, y_class, le.classes_)
    plot_confusion_matrices(cms, le.classes_)
    plot_classification_comparison(class_results)

    fitted_reg_models, reg_results, X_reg, reg_splits = train_regression_models(X, y_reg)
    plot_regression_comparison(reg_results)

    rf_class_importance = plot_feature_importance(
        fitted_class_models["Random Forest"], list(X.columns),
        "Top 20 Feature Importances — Would-Recommend Classifier (Random Forest)",
        "12_feature_importance_classification"
    )
    rf_reg_importance = plot_feature_importance(
        fitted_reg_models["Random Forest Regressor"], list(X_reg.columns),
        "Top 20 Feature Importances — Rating Regressor (Random Forest)",
        "13_feature_importance_regression"
    )

    save_models(fitted_class_models, fitted_reg_models, le)

    with open(f"{MODEL_DIR}/classification_results.json", "w") as f:
        json.dump(class_results, f, indent=2, default=str)
    with open(f"{MODEL_DIR}/regression_results.json", "w") as f:
        json.dump(reg_results, f, indent=2, default=str)
    with open(f"{MODEL_DIR}/feature_importance_classification.json", "w") as f:
        json.dump(rf_class_importance, f, indent=2)
    with open(f"{MODEL_DIR}/feature_importance_regression.json", "w") as f:
        json.dump(rf_reg_importance, f, indent=2)

    print("\n=== CLASSIFICATION RESULTS ===")
    for name, r in class_results.items():
        print(f"{name}: Acc={r['test_accuracy']:.3f} F1={r['test_f1_weighted']:.3f} CV_Acc={r['cv_accuracy_mean']:.3f}(+/-{r['cv_accuracy_std']:.3f})")

    print("\n=== REGRESSION RESULTS ===")
    for name, r in reg_results.items():
        print(f"{name}: RMSE={r['test_rmse']:.3f} R2={r['test_r2']:.3f} CV_RMSE={r['cv_rmse_mean']:.3f}(+/-{r['cv_rmse_std']:.3f})")

    print("\nModels and metrics saved to", MODEL_DIR)
