
import json
from pathlib import Path

import pandas as pd
import yaml
import joblib
import mlflow
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

with open("params.yaml") as f:
    params = yaml.safe_load(f)["train"]

train = pd.read_csv("data/processed/train.csv")
test = pd.read_csv("data/processed/test.csv")

features = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

X_train = train[features]
y_train = train["Machine failure"]

X_test = test[features]
y_test = test["Machine failure"]

preprocessor = ColumnTransformer(
    [
        (
            "category",
            OneHotEncoder(handle_unknown="ignore"),
            ["Type"]
        )
    ],
    remainder="passthrough"
)

model = Pipeline([
    ("preprocessing", preprocessor),
    (
        "classifier",
        RandomForestClassifier(
            **params,
            n_jobs=-1
        )
    )
])

# Read DVC dataset version
with open("dvc.lock") as f:
    lock = yaml.safe_load(f)

data_version = next(
    dep["md5"]
    for dep in lock["stages"]["validate"]["deps"]
    if dep["path"] == "data/raw/ai4i2020.csv"
)

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("STC-MLOps2026-Assignment-1")

Path("reports").mkdir(
    parents=True, exist_ok=True
)

with mlflow.start_run(
    run_name="Random-Forest-Baseline"
):
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = {
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),
        "f1": float(
            f1_score(
                y_test, predictions,
                pos_label=1, zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_test, predictions,
                pos_label=1, zero_division=0
            )
        )
    }

    mlflow.log_params(params)
    mlflow.log_param("model", "RandomForest")
    mlflow.log_metrics(metrics)
    mlflow.set_tag("data_version", data_version)

    cm = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No failure", "Failure"]
    )

    display.plot(cmap="Blues")
    plt.title("Random Forest Confusion Matrix")
    plt.tight_layout()
    plt.savefig(
        "reports/confusion_matrix.png", dpi=200
    )
    plt.close()

    mlflow.log_artifact(
        "reports/confusion_matrix.png"
    )

    joblib.dump(model, "reports/model.joblib")

    with open("reports/metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    print("\nMODEL TRAINING COMPLETED")
    print("Accuracy:", metrics["accuracy"])
    print("F1 Score:", metrics["f1"])
    print("Recall:", metrics["recall"])
    print("Data Version:", data_version)
    print("Confusion Matrix:\n", cm)
    print("MLflow logging successful")
