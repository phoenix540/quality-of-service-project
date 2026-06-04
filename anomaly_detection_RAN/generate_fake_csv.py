# generate_fake_csv.py
import pandas as pd
from data_utils import generate_fake_data
from data_utils import save_fake_csv

# Generate 3000 rows of synthetic LTE data (same as notebook)
# df_fake = generate_fake_data(n_rows=3000, anomaly_fraction=0.03)

# # Save to CSV
# csv_path = "fake_lte_anomaly_data.csv"
# df_fake.to_csv(csv_path, index=False)
# print(f"Fake CSV saved to: {csv_path}")
# print(f"Shape: {df_fake.shape}")
# print(f"Columns: {df_fake.columns.tolist()}")


# generate_csv.py
from data_utils import generate_fake_data

df = generate_fake_data(n_rows=3000, anomaly_fraction=0.03)
df.to_csv("fake_lte_data.csv", index=False)
print("fake_lte_data.csv created with 3000 rows and ~3% anomalies.")