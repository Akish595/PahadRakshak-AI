
import pandas as pd
import numpy as np

np.random.seed(42)

n = 2000

data = pd.DataFrame({
    "rainfall": np.random.uniform(0, 300, n),
    "slope": np.random.uniform(5, 70, n),
    "soil_moisture": np.random.uniform(10, 100, n),
    "temperature": np.random.uniform(0, 40, n),
    "elevation": np.random.uniform(500, 3500, n)
})

score = (
    data["rainfall"] / 300 * 40 +
    data["slope"] / 70 * 30 +
    data["soil_moisture"] / 100 * 30
)

data["risk"] = np.where(
    score >= 65, "High",
    np.where(score >= 40, "Medium", "Low")
)

data = data.round(2)

data.to_csv("landslide_data.csv", index=False)

print("Dataset created successfully!")
print("Total records:", len(data))
print(data.head())
print(data["risk"].value_counts())
