
import argparse
from pathlib import Path

import great_expectations as gx
import pandas as pd
import yaml

parser = argparse.ArgumentParser()
parser.add_argument(
    "--input",
    default="data/raw/ai4i2020.csv"
)
parser.add_argument(
    "--output",
    default=None
)
args = parser.parse_args()

df = pd.read_csv(args.input)

with open("data_contract.yaml") as f:
    contract = yaml.safe_load(f)["columns"]

context = gx.get_context(mode="ephemeral")

source = context.data_sources.add_pandas(
    name="ai4i_source"
)

asset = source.add_dataframe_asset(
    name="ai4i_dataset"
)

definition = asset.add_batch_definition_whole_dataframe(
    "full_dataset"
)

batch = definition.get_batch(
    batch_parameters={"dataframe": df}
)

E = gx.expectations
checks = []

checks.append((
    "Dataset column names",
    E.ExpectTableColumnsToMatchSet(
        column_set=list(contract)
    )
))

for column, rules in contract.items():

    if not rules.get("nullable", True):
        checks.append((
            f"{column}: No missing values",
            E.ExpectColumnValuesToNotBeNull(
                column=column
            )
        ))

    if "allowed_values" in rules:
        checks.append((
            f"{column}: Allowed values",
            E.ExpectColumnValuesToBeInSet(
                column=column,
                value_set=rules["allowed_values"]
            )
        ))

    if "min" in rules and "max" in rules:
        checks.append((
            f"{column}: Valid range",
            E.ExpectColumnValuesToBeBetween(
                column=column,
                min_value=rules["min"],
                max_value=rules["max"]
            )
        ))

    if rules.get("unique"):
        checks.append((
            f"{column}: Unique values",
            E.ExpectColumnValuesToBeUnique(
                column=column
            )
        ))

    if "pattern" in rules:
        checks.append((
            f"{column}: Valid pattern",
            E.ExpectColumnValuesToMatchRegex(
                column=column,
                regex=rules["pattern"]
            )
        ))

print("\nGREAT EXPECTATIONS VALIDATION")
print("Dataset:", args.input)
print("Total rows:", len(df))
print("-" * 50)

failed = 0

for name, expectation in checks:
    result = batch.validate(expectation)

    if result.success:
        print("PASS:", name)
    else:
        failed += 1
        print("FAIL:", name)
        print(
            "Unexpected values:",
            result.result.get("unexpected_count", "N/A")
        )

print("-" * 50)
print("Total expectations:", len(checks))
print("Failed expectations:", failed)

if failed > 0:
    print("DATA VALIDATION FAILED")
    raise SystemExit(1)

print("DATA VALIDATION PASSED")

if args.output:
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    print("Validated data saved:", output)
