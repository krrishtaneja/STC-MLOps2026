
import logging
import os
import random
from contextlib import asynccontextmanager
from typing import Literal

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, Request
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, ConfigDict, Field

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ai4i-api")

MODEL_NAME = "ai4i-clf"

CANARY_PERCENT = float(
    os.getenv("CANARY_PERCENT", "0")
)

if not 0 <= CANARY_PERCENT <= 100:
    raise ValueError("Invalid canary percentage")


class PredictionInput(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False
    )

    type: Literal["L", "M", "H"]

    air_temperature: float = Field(ge=295, le=305)
    process_temperature: float = Field(ge=300, le=320)
    rotational_speed: int = Field(ge=0, le=5000)
    torque: float = Field(ge=0, le=100)
    tool_wear: int = Field(ge=0, le=300)


@asynccontextmanager
async def lifespan(app: FastAPI):

    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI",
        "http://127.0.0.1:5000"
    )

    mlflow.set_tracking_uri(tracking_uri)

    client = MlflowClient()

    app.state.models = {}
    app.state.versions = {}

    aliases = ["champion"]

    if CANARY_PERCENT > 0:
        aliases.append("challenger")

    for alias in aliases:

        version = client.get_model_version_by_alias(
            MODEL_NAME, alias
        )

        app.state.models[alias] = (
            mlflow.sklearn.load_model(
                f"models:/{MODEL_NAME}@{alias}"
            )
        )

        app.state.versions[alias] = str(version.version)

        logger.info(
            "%s model loaded: version %s",
            alias,
            version.version
        )

    logger.info(
        "Canary routing: %.1f%% champion, %.1f%% challenger",
        100 - CANARY_PERCENT,
        CANARY_PERCENT
    )

    yield


app = FastAPI(
    title="AI4I Machine Failure Prediction API",
    description="STC-MLOps2026 Assignment 3",
    version="0.2.0",
    lifespan=lifespan
)


@app.get("/health")
def health(request: Request):

    return {
        "status": "healthy",
        "model_name": MODEL_NAME,
        "model_alias": "champion",
        "model_version": request.app.state.versions["champion"],
        "model_versions": request.app.state.versions,
        "champion_percentage": 100 - CANARY_PERCENT,
        "challenger_percentage": CANARY_PERCENT
    }


@app.post("/predict")
def predict(data: PredictionInput, request: Request):

    features = pd.DataFrame([{
        "Type": data.type,
        "Air temperature [K]": data.air_temperature,
        "Process temperature [K]": data.process_temperature,
        "Rotational speed [rpm]": data.rotational_speed,
        "Torque [Nm]": data.torque,
        "Tool wear [min]": data.tool_wear
    }])

    if random.random() < CANARY_PERCENT / 100:
        alias = "challenger"
    else:
        alias = "champion"

    model = request.app.state.models[alias]
    version = request.app.state.versions[alias]

    probability = float(
        model.predict_proba(features)[0, 1]
    )

    prediction = int(
        model.predict(features)[0]
    )

    logger.info(
        "Prediction served by %s version %s",
        alias,
        version
    )

    return {
        "failure_probability": round(probability, 6),
        "predicted_label": prediction,
        "model_name": MODEL_NAME,
        "model_alias": alias,
        "model_version": version
    }
