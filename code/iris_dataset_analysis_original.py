
# Open-Source Project Analysis Using the Iris Dataset
# Compatible with Kaggle and Seaborn Iris CSV datasets
# Works in VS Code, Python, Jupyter and Google Colab

# 1. Import required libraries
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 2. Configure visual style
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.figsize"] = (8, 5)

# 3. Define dataset location
DATA_PATH = Path(__file__).resolve().parent / "Iris.csv"

# 4. Load the CSV dataset
if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}\n"
        "Place Iris.csv in the same folder as this Python script."
    )

df = pd.read_csv(DATA_PATH)

# 5. Standardize column names
df.columns = df.columns.str.strip()

df = df.rename(columns={
    "sepal_length": "SepalLengthCm",
    "sepal_width": "SepalWidthCm",
    "petal_length": "PetalLengthCm",
    "petal_width": "PetalWidthCm",
    "species": "Species"
})

print("\nFirst five records:")
print(df.head())

# 6. Inspect dataset dimensions
print("\nDataset shape (rows, columns):", df.shape)

# 7. Inspect column names
print("\nColumn names:")
print(df.columns.tolist())

# 8. Inspect data types and non-null counts
print("\nDataFrame information:")
df.info()

# 9. Descriptive statistics
print("\nDescriptive statistics:")
print(df.describe())

# 10. Validate required target column
if "Species" not in df.columns:
    raise KeyError(
        "Species column not found. Please check your CSV file."
    )

# 11. Species distribution
print("\nSpecies counts:")
print(df["Species"].value_counts())

print("\nSpecies proportions:")
print(df["Species"].value_counts(normalize=True).round(3))

# 12. Check missing values
print("\nMissing values by column:")
print(df.isnull().sum())

missing_total = int(df.isnull().sum().sum())
print("\nTotal missing cells:", missing_total)

# 13. Check duplicate rows
duplicate_count = int(df.duplicated().sum())
print("Exact duplicate rows:", duplicate_count)

# 14. Create a working copy
data = df.copy()

# 15. Remove Id column if available
if "Id" in data.columns:
    data = data.drop(columns=["Id"])

# 16. Define measurement features
feature_cols = [
    "SepalLengthCm",
    "SepalWidthCm",
    "PetalLengthCm",
    "PetalWidthCm"
]

# 17. Validate required columns
missing_features = [
    col for col in feature_cols if col not in data.columns
]

if missing_features:
    raise KeyError(
        f"Required measurement columns are missing: {missing_features}"
    )

# 18. Convert measurements into numeric values
for col in feature_cols:
    data[col] = pd.to_numeric(data[col], errors="coerce")

# 19. Check missing values after conversion
print("\nMissing values after numeric conversion:")
print(data[feature_cols + ["Species"]].isnull().sum())

# 20. Handle missing measurement values
for col in feature_cols:
    if data[col].isnull().any():
        data[col] = data[col].fillna(data[col].median())

# 21. Remove records without species labels
data = data.dropna(subset=["Species"])

# 22. Verify cleaned dataset
print("\nWorking dataset shape:", data.shape)

print("\nUnique species labels:")
print(sorted(data["Species"].astype(str).unique()))

# 23. Mean measurements by species
print("\nMean measurements for each species:")
print(data.groupby("Species")[feature_cols].mean().round(2))

# 24. Species distribution plot
plt.figure()
sns.countplot(
    data=data,
    x="Species",
    order=sorted(data["Species"].unique())
)
plt.title("Number of Samples per Iris Species")
plt.xlabel("Species")
plt.ylabel("Sample Count")
plt.xticks(rotation=15)
plt.tight_layout()
plt.show()

# 25. Feature distribution histograms
for feature in feature_cols:
    plt.figure()
    sns.histplot(
        data=data,
        x=feature,
        hue="Species",
        kde=True,
        element="step"
    )
    plt.title(f"Distribution of {feature} by Species")
    plt.xlabel(feature)
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.show()

# 26. Boxplots for feature comparison
for feature in feature_cols:
    plt.figure()
    sns.boxplot(
        data=data,
        x="Species",
        y=feature
    )
    plt.title(f"{feature} by Species")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.show()

# 27. Petal length vs petal width scatter plot
plt.figure()
sns.scatterplot(
    data=data,
    x="PetalLengthCm",
    y="PetalWidthCm",
    hue="Species",
    style="Species",
    s=75
)
plt.title("Petal Length vs. Petal Width")
plt.tight_layout()
plt.show()

# 28. Correlation matrix
correlation = data[feature_cols].corr()

print("\nFeature correlation matrix:")
print(correlation.round(2))

plt.figure()
sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
    fmt=".2f"
)
plt.title("Correlation Between Iris Measurements")
plt.tight_layout()
plt.show()

# 29. Pair plot
sns.pairplot(
    data=data,
    vars=feature_cols,
    hue="Species",
    corner=True
)
plt.suptitle(
    "Pairwise Relationships in the Iris Dataset",
    y=1.02
)
plt.show()

# 30. Save cleaned dataset
OUTPUT_PATH = Path(__file__).resolve().parent / "iris_cleaned.csv"

data.to_csv(OUTPUT_PATH, index=False)

print(f"\nCleaned dataset saved to: {OUTPUT_PATH}")

# 31. Final validation summary
print("\n========== VALIDATION SUMMARY ==========")
print("Total rows:", len(data))
print("Measurement features:", len(feature_cols))
print("Target column: Species")
print(
    "Missing values:",
    int(data[feature_cols + ["Species"]].isnull().sum().sum())
)
print("Duplicate rows:", int(data.duplicated().sum()))

print("\nSpecies distribution:")
print(data["Species"].value_counts())

print("\nDataset analysis completed successfully!")
