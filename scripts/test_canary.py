
import csv
import json
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import requests


def run_canary_test():

    url = "http://127.0.0.1:8002"

    output = Path("reports/assignment3")
    output.mkdir(parents=True, exist_ok=True)

    test = pd.read_csv(
        "data/processed/test.csv"
    ).sample(n=1000, random_state=42)

    counts = Counter()
    failures = 0
    records = []

    with requests.Session() as session:

        health = session.get(
            f"{url}/health", timeout=10
        )
        health.raise_for_status()

        config = health.json()

        if config["challenger_percentage"] != 10:
            raise RuntimeError("Canary is not set to 10%")

        for number, (_, row) in enumerate(
            test.iterrows(), start=1
        ):

            payload = {
                "type": str(row["Type"]),
                "air_temperature": float(
                    row["Air temperature [K]"]
                ),
                "process_temperature": float(
                    row["Process temperature [K]"]
                ),
                "rotational_speed": int(
                    row["Rotational speed [rpm]"]
                ),
                "torque": float(row["Torque [Nm]"]),
                "tool_wear": int(row["Tool wear [min]"])
            }

            start = time.perf_counter()

            record = {
                "request_id": number,
                "status": "",
                "model_alias": "",
                "model_version": "",
                "failure_probability": "",
                "predicted_label": "",
                "latency_ms": 0,
                "error": ""
            }

            try:

                response = session.post(
                    f"{url}/predict",
                    json=payload,
                    timeout=10
                )

                record["status"] = response.status_code

                response.raise_for_status()

                result = response.json()

                alias = result["model_alias"]
                version = str(result["model_version"])

                if config["model_versions"].get(alias) != version:
                    raise ValueError("Unexpected model version")

                record["model_alias"] = alias
                record["model_version"] = version
                record["failure_probability"] = (
                    result["failure_probability"]
                )
                record["predicted_label"] = (
                    result["predicted_label"]
                )

                counts[alias] += 1

            except (
                requests.RequestException,
                ValueError,
                KeyError
            ) as error:

                failures += 1
                record["error"] = str(error)

            record["latency_ms"] = round(
                (time.perf_counter() - start) * 1000,
                2
            )

            records.append(record)

            if number % 100 == 0:
                print(f"Completed {number}/1000 requests")

    total = len(records)
    successful = sum(counts.values())

    summary = {
        "total_requests": total,
        "successful_requests": successful,
        "failed_requests": failures,
        "error_rate_percent": round(
            failures / total * 100, 2
        ),
        "models": {}
    }

    for alias in ["champion", "challenger"]:

        count = counts[alias]

        summary["models"][alias] = {
            "version": config["model_versions"][alias],
            "requests": count,
            "observed_percentage": round(
                count / successful * 100, 2
            ) if successful else 0
        }

    with open(
        output / "canary_requests.csv",
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=records[0].keys()
        )

        writer.writeheader()
        writer.writerows(records)

    with open(
        output / "canary_summary.json", "w"
    ) as f:

        json.dump(summary, f, indent=4)

    print("\nCANARY TEST COMPLETED")
    print(json.dumps(summary, indent=4))

    print("\nEvidence saved successfully.")

    if successful < 500 or not all(
        counts[alias] for alias in ["champion", "challenger"]
    ):
        raise RuntimeError("Insufficient canary evidence")


if __name__ == "__main__":
    run_canary_test()
