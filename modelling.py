import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from imblearn.over_sampling import SMOTE

import mlflow
import mlflow.sklearn

# MLflow Local
mlflow.set_tracking_uri(
    "http://127.0.0.1:5000"
)

mlflow.set_experiment(
    "Stroke_Baseline"
)

# Load Data
df = pd.read_csv(
    "stroke_preprocessing.csv"
)

X = df.drop(
    "stroke",
    axis=1
)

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

mlflow.sklearn.autolog()

with mlflow.start_run(
    run_name="RF_Stroke_Baseline"
):

    model = RandomForestClassifier(
        random_state=42
    )

    model.fit(
        X_train_resampled,
        y_train_resampled
    )

    y_pred = model.predict(
        X_test
    )

    print(
        "Accuracy:",
        accuracy_score(y_test, y_pred)
    )

    print(
        "Precision:",
        precision_score(y_test, y_pred)
    )

    print(
        "Recall:",
        recall_score(y_test, y_pred)
    )

    print(
        "F1:",
        f1_score(y_test, y_pred)
    )