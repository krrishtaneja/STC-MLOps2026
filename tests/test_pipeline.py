
import os

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.metrics import precision_score, recall_score

from src.tune import build_model, select_features


@pytest.fixture(scope="session")
def train_data():
    return pd.read_csv("data/processed/train.csv")


@pytest.fixture(scope="session")
def test_data():
    return pd.read_csv("data/processed/test.csv")


@pytest.fixture(scope="session")
def processed_data(train_data, test_data):
    return pd.concat(
        [train_data, test_data],
        ignore_index=True
    )


@pytest.fixture(scope="session")
def champion(train_data):

    # Test the registered model locally.
    if os.getenv("A2_TEST_REGISTERED_MODEL") == "1":

        mlflow.set_tracking_uri(
            "http://127.0.0.1:5000"
        )

        return mlflow.sklearn.load_model(
            "models:/ai4i-clf@champion"
        )

    # Reproduce the champion in GitHub Actions.
    with open("champion_params.yaml") as f:
        params = yaml.safe_load(f)

    model = build_model(params)

    model.fit(
        select_features(train_data),
        train_data["Machine failure"]
    )

    return model


# ==============================
# CODE LAYER
# ==============================

def test_feature_selection(test_data):

    expected_features = [
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]"
    ]

    original = test_data.head(5).copy()

    features = select_features(original)

    assert list(features.columns) == expected_features
    assert features.shape == (5, 7)

    pd.testing.assert_frame_equal(
        original,
        test_data.head(5)
    )


# ==============================
# DATA LAYER
# ==============================

def test_dataset_schema(processed_data):

    with open("data_contract.yaml") as f:
        contract = yaml.safe_load(f)["columns"]

    assert len(processed_data.columns) == 14

    assert set(processed_data.columns) == set(contract)

    assert set(
        processed_data["Machine failure"].unique()
    ) == {0, 1}


def test_no_missing_values(processed_data):

    assert not processed_data.isna().any().any()


def test_sensor_ranges(processed_data):

    with open("data_contract.yaml") as f:
        contract = yaml.safe_load(f)["columns"]

    for column, rules in contract.items():

        if "min" in rules and "max" in rules:

            assert processed_data[column].between(
                rules["min"],
                rules["max"]
            ).all(), f"Invalid range in {column}"


# ==============================
# MODEL LAYER
# ==============================

def test_minimum_recall(champion, test_data):

    X = select_features(test_data)
    y = test_data["Machine failure"]

    predictions = champion.predict(X)

    recall = recall_score(
        y, predictions, zero_division=0
    )

    assert recall > 0.65, (
        f"Recall too low: {recall:.4f}"
    )


def test_minimum_precision(champion, test_data):

    X = select_features(test_data)
    y = test_data["Machine failure"]

    predictions = champion.predict(X)

    precision = precision_score(
        y, predictions, zero_division=0
    )

    assert precision >= 0.50, (
        f"Precision too low: {precision:.4f}"
    )


def test_identifier_invariance(champion, test_data):

    original = test_data.head(200).copy()
    changed = original.copy()

    changed["UDI"] = changed["UDI"] + 10000
    changed["Product ID"] = "H99999"

    original_predictions = champion.predict(
        select_features(original)
    )

    changed_predictions = champion.predict(
        select_features(changed)
    )

    np.testing.assert_array_equal(
        original_predictions,
        changed_predictions
    )

    original_probabilities = champion.predict_proba(
        select_features(original)
    )

    changed_probabilities = champion.predict_proba(
        select_features(changed)
    )

    np.testing.assert_allclose(
        original_probabilities,
        changed_probabilities,
        rtol=0,
        atol=1e-10
    )


def test_directional_failure_probability(
    champion, test_data
):

    original = select_features(test_data)

    original_probabilities = champion.predict_proba(
        original
    )[:, 1]

    for changes in [
        {"Torque [Nm]": 5},
        {"Tool wear [min]": 10},
        {"Torque [Nm]": 5, "Tool wear [min]": 10}
    ]:

        increased = original.copy()

        for column, amount in changes.items():

            limit = (
                100 if column == "Torque [Nm]"
                else 300
            )

            increased[column] = (
                increased[column] + amount
            ).clip(upper=limit)

        increased_probabilities = (
            champion.predict_proba(increased)[:, 1]
        )

        assert np.all(
            increased_probabilities
            >= original_probabilities - 1e-10
        ), f"Directional test failed: {changes}"
