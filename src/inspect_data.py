
import pandas as pd
from pathlib import Path

DATA_PATH = Path("data/raw/internships_newgrad_10k.csv")

print("=" * 50)
print("InternLens Dataset Inspection")
print("=" * 50)

# Load dataset
df = pd.read_csv(DATA_PATH, low_memory=False)

# Basic information
print("\n[1] Dataset Size")
print("Rows:", len(df))
print("Columns:", len(df.columns))

# Column names
print("\n[2] Column Names")
print(df.columns.tolist())

# Missing values
print("\n[3] Missing Values")
print(df.isnull().sum().to_string())

# Duplicate records
print("\n[4] Duplicate Rows")
print(df.duplicated().sum())

# Sample records
print("\n[5] Sample Records")
print(df.head(3).to_string(max_cols=10))

print("\nInspection completed!")
