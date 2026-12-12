
import json
from pathlib import Path

import joblib
import matplotlib
import mlflow
import mlflow.sklearn
import optuna
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

TARGET = "Machine failure"
OUTPUT = Path("reports/assignment2")


def select_features(df):
    return df[FEATURES].copy()


def build_model(params):

    preprocessor = ColumnTransformer([
        (
            "category",
            OneHotEncoder(
                categories=[["L", "M", "H"]],
                handle_unknown="ignore",
                sparse_output=False
            ),
            ["Type"]
        ),
        (
            "numeric",
            "passthrough",
            FEATURES[1:]
        )
    ])

    # Three encoded categories and five numeric features.
    # Failure probability must not decrease when
    # torque or tool wear increases.
    constraints = [0, 0, 0, 0, 0, 0, 1, 1]

    if params["family"] == "random_forest":

        classifier = RandomForestClassifier(
            n_estimators=params["rf_n_estimators"],
            max_depth=params["rf_max_depth"],
            min_samples_leaf=params["rf_min_samples_leaf"],
            class_weight=params["rf_class_weight"],
            monotonic_cst=constraints,
            random_state=42,
            n_jobs=-1
        )

    else:

        classifier = HistGradientBoostingClassifier(
            max_iter=params["gb_max_iter"],
            learning_rate=params["gb_learning_rate"],
            max_leaf_nodes=params["gb_max_leaf_nodes"],
            class_weight=params["gb_class_weight"],
            monotonic_cst=constraints,
            early_stopping=False,
            random_state=42
        )

    return Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", classifier)
    ])


def evaluate(model, X, y):

    predictions = model.predict(X)

    return {
        "accuracy": float(
            accuracy_score(y, predictions)
        ),
        "precision": float(
            precision_score(y, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y, predictions, zero_division=0)
        ),
        "f1": float(
            f1_score(y, predictions, zero_division=0)
        )
    }


def run_search(n_trials=24):

    OUTPUT.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("ai4i-failure")

    train = pd.read_csv("data/processed/train.csv")
    test = pd.read_csv("data/processed/test.csv")

    X_train = select_features(train)
    y_train = train[TARGET]

    X_test = select_features(test)
    y_test = test[TARGET]

    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.25,
        random_state=42,
        stratify=y_train
    )

    with open("dvc.lock") as f:
        lock = yaml.safe_load(f)

    data_version = next(
        dep["md5"]
        for dep in lock["stages"]["validate"]["deps"]
        if dep["path"] == "data/raw/ai4i2020.csv"
    )

    results = []

    def objective(trial):

        family = trial.suggest_categorical(
            "family",
            ["random_forest", "gradient_boosting"]
        )

        if family == "random_forest":

            trial.suggest_int(
                "rf_n_estimators", 80, 180
            )
            trial.suggest_int(
                "rf_max_depth", 5, 20
            )
            trial.suggest_int(
                "rf_min_samples_leaf", 1, 6
            )
            trial.suggest_categorical(
                "rf_class_weight", [None, "balanced"]
            )

        else:

            trial.suggest_int(
                "gb_max_iter", 60, 180
            )
            trial.suggest_float(
                "gb_learning_rate", 0.03, 0.2,
                log=True
            )
            trial.suggest_int(
                "gb_max_leaf_nodes", 15, 63
            )
            trial.suggest_categorical(
                "gb_class_weight", [None, "balanced"]
            )

        with mlflow.start_run(
            run_name=f"Trial-{trial.number + 1:02d}-{family}",
            nested=True
        ):

            model = build_model(trial.params)
            model.fit(X_fit, y_fit)

            metrics = evaluate(model, X_val, y_val)

            precision = metrics["precision"]
            recall = metrics["recall"]

            eligible = precision >= 0.5

            # Reject models below the precision requirement.
            score = recall if eligible else -1.0

            mlflow.log_params(trial.params)

            mlflow.log_metrics({
                f"val_{key}": value
                for key, value in metrics.items()
            })

            mlflow.log_metric("objective_score", score)
            mlflow.log_metric("constraint_met", int(eligible))
            mlflow.set_tag("data_version", data_version)

            trial.set_user_attr("precision", precision)
            trial.set_user_attr("recall", recall)
            trial.set_user_attr("constraint_met", eligible)

            results.append({
                "trial": trial.number + 1,
                "family": family,
                "precision": precision,
                "recall": recall,
                "f1": metrics["f1"],
                "constraint_met": eligible
            })

            print(
                f"Trial {trial.number + 1}: "
                f"{family} | "
                f"Precision={precision:.4f} | "
                f"Recall={recall:.4f} | "
                f"Eligible={eligible}"
            )

            return score

    with mlflow.start_run(
        run_name="Optuna-Hyperparameter-Search"
    ):

        mlflow.log_param("n_trials", n_trials)
        mlflow.log_param("minimum_precision", 0.5)
        mlflow.log_param("random_state", 42)
        mlflow.set_tag("data_version", data_version)

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=42)
        )

        # Ensure both model families are evaluated.
        study.enqueue_trial({
            "family": "random_forest"
        })

        study.enqueue_trial({
            "family": "gradient_boosting"
        })

        study.optimize(objective, n_trials=n_trials)

        results_df = pd.DataFrame(results)

        results_df.to_csv(
            OUTPUT / "search_results.csv",
            index=False
        )

        eligible_trials = [
            trial for trial in study.trials
            if trial.user_attrs.get("constraint_met", False)
        ]

        if not eligible_trials:
            raise RuntimeError(
                "No trial satisfied precision >= 0.5"
            )

        best = max(
            eligible_trials,
            key=lambda t: (
                t.value,
                t.user_attrs["precision"]
            )
        )

        # Retrain the selected model using all training rows.
        best_model = build_model(best.params)
        best_model.fit(X_train, y_train)

        # Evaluate on the untouched test set.
        test_metrics = evaluate(
            best_model, X_test, y_test
        )

        mlflow.log_params(best.params)

        mlflow.log_metrics({
            "best_val_recall": best.user_attrs["recall"],
            "best_val_precision": best.user_attrs["precision"]
        })

        mlflow.log_metrics({
            f"test_{key}": value
            for key, value in test_metrics.items()
        })

        # Save the selected model to MLflow.
        
        model_info = mlflow.sklearn.log_model(
            best_model,
            name="champion_candidate",
            input_example=X_train.head(5),
            skops_trusted_types=[
                "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"
            ]
        )


        joblib.dump(
            best_model,
            OUTPUT / "best_model.joblib"
        )

        summary = {
            "trial_count": len(results),
            "best_trial": best.number + 1,
            "best_params": best.params,
            "validation_precision": best.user_attrs["precision"],
            "validation_recall": best.user_attrs["recall"],
            "test_metrics": test_metrics,
            "model_uri": model_info.model_uri,
            "data_version": data_version
        }

        with open(
            OUTPUT / "best_model_info.json", "w"
        ) as f:
            json.dump(summary, f, indent=4)

        # Generate precision-recall scatter plot.
        fig, ax = plt.subplots(figsize=(9, 6))

        for family, group in results_df.groupby("family"):

            ax.scatter(
                group["precision"],
                group["recall"],
                label=family,
                alpha=0.75,
                s=70
            )

        ax.axvline(
            0.5,
            color="red",
            linestyle="--",
            label="Minimum precision = 0.5"
        )

        ax.scatter(
            best.user_attrs["precision"],
            best.user_attrs["recall"],
            marker="*",
            color="gold",
            edgecolor="black",
            s=300,
            label="Selected model",
            zorder=5
        )

        ax.set_xlabel("Validation Precision")
        ax.set_ylabel("Validation Recall")
        ax.set_title("Optuna Hyperparameter Search")
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.25)
        ax.legend()

        fig.tight_layout()
        fig.savefig(
            OUTPUT / "search_scatter.png",
            dpi=200
        )
        plt.close(fig)

        mlflow.log_artifact(
            str(OUTPUT / "search_scatter.png")
        )

        mlflow.log_artifact(
            str(OUTPUT / "search_results.csv")
        )

        mlflow.log_artifact(
            str(OUTPUT / "best_model_info.json")
        )

        print("\n" + "=" * 55)
        print("HYPERPARAMETER SEARCH COMPLETED")
        print("Total trials:", len(results))
        print("Eligible trials:", len(eligible_trials))
        print("Best trial:", best.number + 1)
        print("Best model:", best.params["family"])
        print("Validation precision:", best.user_attrs["precision"])
        print("Validation recall:", best.user_attrs["recall"])

        print("\nFINAL TEST METRICS")

        for key, value in test_metrics.items():
            print(f"{key}: {value:.4f}")

        print("\nModel URI:", model_info.model_uri)
        print("Results saved to:", OUTPUT)
        print("=" * 55)

        return summary


if __name__ == "__main__":
    run_search()
