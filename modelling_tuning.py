import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    auc
)
from sklearn.utils import estimator_html_repr
from imblearn.over_sampling import SMOTE

import mlflow
import mlflow.sklearn
import dagshub

import matplotlib.pyplot as plt
import seaborn as sns

import warnings
warnings.filterwarnings("ignore")

# DAGSHUB + MLFLOW CONFIG
REPO_OWNER = "ZckFdy"
REPO_NAME = "stroke-mlflow"

dagshub.init(
    repo_owner=REPO_OWNER,
    repo_name=REPO_NAME,
    mlflow=True
)

mlflow.sklearn.autolog()
mlflow.set_experiment("Stroke_RF_Tuned")

# LOAD DATA
df = pd.read_csv("stroke_preprocessing.csv")

X = df.drop("stroke", axis=1)
y = df["stroke"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# SMOTE
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(
    X_train,
    y_train
)

# HYPERPARAMETER TUNING
param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [None, 10],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2]
}

grid = GridSearchCV(
    estimator=RandomForestClassifier(random_state=42),
    param_grid=param_grid,
    cv=3,
    scoring="accuracy",
    n_jobs=-1
)

grid.fit(
    X_train_resampled,
    y_train_resampled
)

best_model = grid.best_estimator_

# MLFLOW LOGGING
with mlflow.start_run(run_name="Stroke_RF_Tuning"):

    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    # PARAMETERS
    mlflow.log_param(
        "best_n_estimators",
        best_model.n_estimators
    )
    mlflow.log_param(
        "best_max_depth",
        best_model.max_depth
    )
    mlflow.log_param(
        "best_min_samples_split",
        best_model.min_samples_split
    )
    mlflow.log_param(
        "best_min_samples_leaf",
        best_model.min_samples_leaf
    )

    mlflow.log_param("cv", 3)
    mlflow.log_param("smote", True)

    # METRICS
    mlflow.log_metric("accuracy", acc)
    mlflow.log_metric("precision", prec)
    mlflow.log_metric("recall", rec)
    mlflow.log_metric("f1_score", f1)
    mlflow.log_metric("roc_auc", roc_auc)

    mlflow.log_metric(
        "best_cv_score",
        grid.best_score_
    )

    # MODEL
    mlflow.sklearn.log_model(
        sk_model=best_model,
        artifact_path="model",
        input_example=X_test.iloc[:5]
    )

    # ARTIFACT 1 - CONFUSION MATRIX
    cm = confusion_matrix(y_test, y_pred)
    fig = plt.figure(figsize=(6, 4))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues"
    )

    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    mlflow.log_figure(
        fig,
        "confusion_matrix.png"
    )

    plt.close()

    # ARTIFACT 2 - METRICS JSON
    metric_info = {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1_score": float(f1),
        "roc_auc": float(roc_auc),
        "best_cv_score": float(grid.best_score_)
    }

    mlflow.log_dict(
        metric_info,
        "metric_info.json"
    )

    # ARTIFACT 3 - ESTIMATOR HTML
    html_repr = estimator_html_repr(best_model)
    mlflow.log_text(
        html_repr,
        "estimator.html"
    )

   # RESULT
    print("\n===== BEST MODEL =====")
    print(f"Accuracy  : {acc:.4f}")
    print(f"Precision : {prec:.4f}")
    print(f"Recall    : {rec:.4f}")
    print(f"F1 Score  : {f1:.4f}")
    print(f"ROC AUC   : {roc_auc:.4f}")
    print(f"Best CV   : {grid.best_score_:.4f}")