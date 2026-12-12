
import pandas as pd

df = pd.read_csv("data/raw/ai4i2020.csv")

# Corrupt 50 torque values
df.loc[0:49, "Torque [Nm]"] = -1

# Remove 20 machine type values
df.loc[50:69, "Type"] = None

df.to_csv("data/corrupted.csv", index=False)

print("Corrupted dataset created successfully")
print("Invalid torque values: 50")
print("Missing Type values: 20")
print("Saved to data/corrupted.csv")
