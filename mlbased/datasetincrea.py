import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("convertt.csv")

# Target size
target_size = 1000

# Randomly sample rows with replacement
new_df = df.sample(n=target_size, replace=True, random_state=42)

# Add small noise to numeric columns
numeric_cols = new_df.select_dtypes(include=['int64','float64']).columns

for col in numeric_cols:
    new_df[col] = new_df[col] + np.random.normal(0, 0.01, size=len(new_df))

# Save new dataset
new_df.to_csv("kidney_isease_10000.csv", index=False)

print("Dataset increased to 1000 records")