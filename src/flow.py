
import subprocess
import sys
from pathlib import Path

from prefect import flow, get_run_logger, task
from prefect.cache_policies import NO_CACHE

ROOT = Path(__file__).resolve().parents[1]


def run_script(script, *args):

    logger = get_run_logger()

    logger.info(f"Running {script}")

    subprocess.run(
        [sys.executable, script, *args],
        cwd=ROOT,
        check=True
    )

    logger.info(f"Successfully completed {script}")


@task(name="Validate Dataset", cache_policy=NO_CACHE)
def validate_data():

    run_script(
        "src/validate.py",
        "--input",
        "data/raw/ai4i2020.csv",
        "--output",
        "data/validated.csv"
    )


@task(name="Prepare Dataset", cache_policy=NO_CACHE)
def prepare_data():

    run_script("src/prepare.py")


@task(name="Train and Tune Model", cache_policy=NO_CACHE)
def train_model():

    run_script("src/tune.py")


@task(name="Register Champion", cache_policy=NO_CACHE)
def register_model():

    run_script("src/register.py")


@flow(name="AI4I-Assignment-2", log_prints=True)
def assignment2_flow():

    validated = validate_data.submit()
    validated.result()

    prepared = prepare_data.submit(
        wait_for=[validated]
    )
    prepared.result()

    trained = train_model.submit(
        wait_for=[prepared]
    )
    trained.result()

    registered = register_model.submit(
        wait_for=[trained]
    )
    registered.result()

    print("\nPREFECT FLOW COMPLETED SUCCESSFULLY")
    print("Validation: Completed")
    print("Data preparation: Completed")
    print("Model training: Completed")
    print("Model registration: Completed")


if __name__ == "__main__":

    assignment2_flow()
