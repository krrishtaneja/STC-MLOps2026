
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

with open("params.yaml") as f:
    params = yaml.safe_load(f)["prepare"]

df = pd.read_csv("data/validated.csv")

train, test = train_test_split(
    df,
    test_size=params["test_size"],
    random_state=params["random_state"],
    stratify=df["Machine failure"]
)

Path("data/processed").mkdir(
    parents=True, exist_ok=True
)

train.to_csv(
    "data/processed/train.csv", index=False
)

test.to_csv(
    "data/processed/test.csv", index=False
)

balance = pd.DataFrame({
    "Dataset": ["Train", "Test"],
    "No failure": [
        (train["Machine failure"] == 0).sum(),
        (test["Machine failure"] == 0).sum()
    ],
    "Failure": [
        (train["Machine failure"] == 1).sum(),
        (test["Machine failure"] == 1).sum()
    ],
    "Total": [len(train), len(test)]
})

Path("reports").mkdir(
    parents=True, exist_ok=True
)

balance.to_csv(
    "reports/class_balance.csv", index=False
)

print("\nCLASS BALANCE")
print(balance.to_string(index=False))
print("\nDATA PREPARATION COMPLETED")
