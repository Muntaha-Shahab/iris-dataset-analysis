# ===== ANALYZED VERSION =====
# This is the group's original script with added explanations ('WHAT IT DOES') for every section.
# The code itself is unchanged. Fixes are in iris_dataset_analysis_corrected.py
#

# Open-Source Project Analysis Using the Iris Dataset
# Compatible with Kaggle and Seaborn Iris CSV datasets
# Works in VS Code, Python, Jupyter and Google Colab

# 1. Import required libraries
# WHAT IT DOES: Loads pathlib (file paths), pandas (tables), numpy (numbers), matplotlib and seaborn (plots). If any is not installed the script stops here with ModuleNotFoundError.
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 2. Configure visual style
# WHAT IT DOES: Sets the seaborn theme (white grid) and default figure size so all plots look consistent.
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.figsize"] = (8, 5)

# 3. Define dataset location
# WHAT IT DOES: Builds the dataset path from the script's own folder using __file__. This is a dependency on the script location and fails in Jupyter/Colab.
DATA_PATH = Path(__file__).resolve().parent / "Iris.csv"

# 4. Load the CSV dataset
# WHAT IT DOES: Checks that Iris.csv exists, otherwise raises a clear FileNotFoundError, then reads it into a DataFrame called df.
if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}\n"
        "Place Iris.csv in the same folder as this Python script."
    )

df = pd.read_csv(DATA_PATH)

# 5. Standardize column names
# WHAT IT DOES: Removes extra spaces in column names and renames lowercase seaborn-style columns (sepal_length...) to the Kaggle-style names (SepalLengthCm...). Prints the first five rows.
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
# WHAT IT DOES: Prints (rows, columns) of the table. Expected: (150, 5).
print("\nDataset shape (rows, columns):", df.shape)

# 7. Inspect column names
# WHAT IT DOES: Prints the list of column names.
print("\nColumn names:")
print(df.columns.tolist())

# 8. Inspect data types and non-null counts
# WHAT IT DOES: df.info() shows each column's data type and non-null count.
print("\nDataFrame information:")
df.info()

# 9. Descriptive statistics
# WHAT IT DOES: df.describe() gives count, mean, std, min, quartiles and max for each numeric column.
print("\nDescriptive statistics:")
print(df.describe())

# 10. Validate required target column
# WHAT IT DOES: Safety check: stops with a KeyError if the target column 'Species' does not exist.
if "Species" not in df.columns:
    raise KeyError(
        "Species column not found. Please check your CSV file."
    )

# 11. Species distribution
# WHAT IT DOES: Counts samples per species and their proportions (each species is 50 samples = 0.333).
print("\nSpecies counts:")
print(df["Species"].value_counts())

print("\nSpecies proportions:")
print(df["Species"].value_counts(normalize=True).round(3))

# 12. Check missing values
# WHAT IT DOES: Counts missing values per column and in total.
print("\nMissing values by column:")
print(df.isnull().sum())

missing_total = int(df.isnull().sum().sum())
print("\nTotal missing cells:", missing_total)

# 13. Check duplicate rows
# WHAT IT DOES: Counts exact duplicate rows. It only counts them, it does not remove them.
duplicate_count = int(df.duplicated().sum())
print("Exact duplicate rows:", duplicate_count)

# 14. Create a working copy
# WHAT IT DOES: Makes a copy (data) so the original df is never changed.
data = df.copy()

# 15. Remove Id column if available
# WHAT IT DOES: Drops the 'Id' column if present, because it is only a row number and not a feature.
if "Id" in data.columns:
    data = data.drop(columns=["Id"])

# 16. Define measurement features
# WHAT IT DOES: Defines the four numeric measurement columns used as features.
feature_cols = [
    "SepalLengthCm",
    "SepalWidthCm",
    "PetalLengthCm",
    "PetalWidthCm"
]

# 17. Validate required columns
# WHAT IT DOES: Checks that all four feature columns exist, otherwise raises KeyError.
missing_features = [
    col for col in feature_cols if col not in data.columns
]

if missing_features:
    raise KeyError(
        f"Required measurement columns are missing: {missing_features}"
    )

# 18. Convert measurements into numeric values
# WHAT IT DOES: Converts the features to numbers; invalid text becomes NaN (errors='coerce').
for col in feature_cols:
    data[col] = pd.to_numeric(data[col], errors="coerce")

# 19. Check missing values after conversion
# WHAT IT DOES: Prints missing values again after the conversion to see if any new NaN appeared.
print("\nMissing values after numeric conversion:")
print(data[feature_cols + ["Species"]].isnull().sum())

# 20. Handle missing measurement values
# WHAT IT DOES: Fills any missing feature value with that column's median.
for col in feature_cols:
    if data[col].isnull().any():
        data[col] = data[col].fillna(data[col].median())

# 21. Remove records without species labels
# WHAT IT DOES: Removes rows that have no species label.
data = data.dropna(subset=["Species"])

# 22. Verify cleaned dataset
# WHAT IT DOES: Prints the cleaned dataset shape and the unique species names.
print("\nWorking dataset shape:", data.shape)

print("\nUnique species labels:")
print(sorted(data["Species"].astype(str).unique()))

# 23. Mean measurements by species
# WHAT IT DOES: Groups by species and prints the mean of each feature. This is the main summary of the data.
print("\nMean measurements for each species:")
print(data.groupby("Species")[feature_cols].mean().round(2))

# 24. Species distribution plot
# WHAT IT DOES: Bar chart of sample counts per species (all equal, 50 each).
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
# WHAT IT DOES: Loop: one histogram with KDE curve per feature, coloured by species, to compare distributions.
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
# WHAT IT DOES: Loop: one boxplot per feature by species, showing median, spread and outliers.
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
# WHAT IT DOES: Scatter plot of petal length vs petal width; the three species form clear groups.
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
# WHAT IT DOES: Computes the correlation matrix of the features and draws it as a heatmap.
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
# WHAT IT DOES: Pair plot: every feature against every other feature plus distributions, coloured by species.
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
# WHAT IT DOES: Saves the cleaned DataFrame as iris_cleaned.csv next to the script.
OUTPUT_PATH = Path(__file__).resolve().parent / "iris_cleaned.csv"

data.to_csv(OUTPUT_PATH, index=False)

print(f"\nCleaned dataset saved to: {OUTPUT_PATH}")

# 31. Final validation summary
# WHAT IT DOES: Prints a final validation summary (rows, features, missing values, duplicates, species counts).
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

