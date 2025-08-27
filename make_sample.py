import pandas as pd
from src.data_loader import load_fd001, get_sensor_columns

# Load training data
train, _ = load_fd001()

# Pick engine 1, last 30 cycles
sample = train[train.engine_id == 1].tail(30)

# Save to processed folder
sample.to_csv("data/processed/sample_engine1_last30.csv", index=False)

print("✅ Sample file saved to data/processed/sample_engine1_last30.csv")
