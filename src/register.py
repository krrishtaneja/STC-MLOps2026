
import json
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient

from tune import select_features


def register_champion():

    mlflow.set_tracking_uri(
        "http://127.0.0.1:5000"
    )

    output = Path("reports/assignment2")

    with open(output / "best_model_info.json") as f:
        info = json.load(f)

    model_name = "ai4i-clf"

    registered = mlflow.register_model(
        model_uri=info["model_uri"],
        name=model_name
    )

    client = MlflowClient()

    client.set_registered_model_alias(
        model_name,
        "champion",
        registered.version
    )

    client.set_model_version_tag(
        model_name,
        registered.version,
        "data_version",
        info["data_version"]
    )

    champion_uri = "models:/ai4i-clf@champion"

    model = mlflow.sklearn.load_model(champion_uri)
    
    test = pd.read_csv(
        "data/processed/test.csv"
    ).head(5)

    X = select_features(test)

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    scores = pd.DataFrame({
        "UDI": test["UDI"],
        "Actual": test["Machine failure"],
        "Prediction": predictions,
        "Failure_probability": probabilities
    })

    scores.to_csv(
        output / "champion_predictions.csv",
        index=False
    )

    print("\nMODEL REGISTRATION SUCCESSFUL")
    print("Model name:", model_name)
    print("Version:", registered.version)
    print("Alias: champion")
    print("Model URI:", champion_uri)

    print("\nPREDICTIONS ON FIVE TEST ROWS")
    print(scores.to_string(index=False))

    return registered.version


if __name__ == "__main__":
    register_champion()
