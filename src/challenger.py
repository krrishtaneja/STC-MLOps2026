
import json
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

from tune import build_model, select_features


def register_challenger():

    mlflow.set_tracking_uri(
        "http://127.0.0.1:5000"
    )

    mlflow.set_experiment("ai4i-failure")

    client = MlflowClient()

    champion = client.get_model_version_by_alias(
        "ai4i-clf", "champion"
    )

    with open("champion_params.yaml") as f:
        params = yaml.safe_load(f)

    # Create a visibly different model
    params["gb_max_leaf_nodes"] = 25

    train = pd.read_csv("data/processed/train.csv")
    test = pd.read_csv("data/processed/test.csv")

    X_train = select_features(train)
    y_train = train["Machine failure"]

    X_test = select_features(test)
    y_test = test["Machine failure"]

    model = build_model(params)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    metrics = {
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),
        "precision": float(
            precision_score(
                y_test, predictions, zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_test, predictions, zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                y_test, predictions, zero_division=0
            )
        ),
    }

    with mlflow.start_run(
        run_name="Assignment3-Challenger"
    ):

        mlflow.log_params(params)
        mlflow.log_metrics(metrics)

        mlflow.set_tag("role", "challenger")

        if "data_version" in champion.tags:
            mlflow.set_tag(
                "data_version",
                champion.tags["data_version"]
            )

        model_info = mlflow.sklearn.log_model(
            model,
            name="challenger_candidate",
            input_example=X_train.head(5),
            skops_trusted_types=[
                "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"
            ]
        )

        registered = mlflow.register_model(
            model_info.model_uri,
            "ai4i-clf"
        )

    client.set_registered_model_alias(
        "ai4i-clf",
        "challenger",
        registered.version
    )

    client.set_model_version_tag(
        "ai4i-clf",
        registered.version,
        "max_leaf_nodes",
        "25"
    )

    # Verify that both aliases work
    challenger = mlflow.sklearn.load_model(
        "models:/ai4i-clf@challenger"
    )

    challenger.predict(X_test.head(5))

    current_champion = (
        client.get_model_version_by_alias(
            "ai4i-clf", "champion"
        )
    )

    assert current_champion.version == champion.version

    output = Path("reports/assignment3")
    output.mkdir(parents=True, exist_ok=True)

    result = {
        "model_name": "ai4i-clf",
        "champion_version": champion.version,
        "challenger_version": registered.version,
        "challenger_uri": "models:/ai4i-clf@challenger",
        "challenger_parameters": params,
        "test_metrics": metrics
    }

    with open(
        output / "challenger_results.json", "w"
    ) as f:
        json.dump(result, f, indent=4)

    print("\nCHALLENGER REGISTRATION SUCCESSFUL")
    print("Model name: ai4i-clf")
    print("Champion version:", champion.version)
    print("Challenger version:", registered.version)
    print("Alias: challenger")
    print("Maximum leaf nodes: 25")

    print("\nCHALLENGER TEST METRICS")

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    print("\nResults saved successfully.")


if __name__ == "__main__":
    register_challenger()
