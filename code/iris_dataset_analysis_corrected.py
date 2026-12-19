# Open-Source Project Analysis Using the Iris Dataset  (CORRECTED VERSION)
# Works as a normal script (VS Code / terminal), in Jupyter and in Google Colab.
# Fixes are marked with "FIX n" comments - see the Error Report for details.

# 1. Import required libraries
from pathlib import Path
import importlib.util

# FIX 1: check dependencies first and give a clear install message
REQUIRED = ["pandas", "numpy", "matplotlib", "seaborn"]
missing_pkgs = [p for p in REQUIRED if importlib.util.find_spec(p) is None]
if missing_pkgs:
    raise SystemExit(
        "Missing libraries: " + ", ".join(missing_pkgs) +
        "\nInstall them with:  pip install " + " ".join(missing_pkgs)
    )

import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

# 2. Configure visual style
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.figsize"] = (8, 5)

# 3. Define folders
# FIX 2: __file__ does not exist in Jupyter/Colab, so fall back to the current folder
try:
    BASE_DIR = Path(__file__).resolve().parent
except NameError:
    BASE_DIR = Path.cwd()

# FIX 3: look for the dataset in several common places and with common file names
SEARCH_DIRS = [BASE_DIR, BASE_DIR / "data", BASE_DIR.parent / "data", Path("/content")]
FILE_NAMES = ["Iris.csv", "iris.csv", "IRIS.csv"]
candidates = [d / n for d in SEARCH_DIRS for n in FILE_NAMES]
DATA_PATH = next((p for p in candidates if p.exists()), None)

if DATA_PATH is None:
    raise FileNotFoundError(
        "Iris.csv not found. Looked in:\n  " +
        "\n  ".join(str(p) for p in candidates) +
        "\nPut Iris.csv in the same folder as this script or in a 'data' folder."
    )
print("Using dataset:", DATA_PATH)

# FIX 4: create the output folders (they were never created before)
OUTPUT_DIR = BASE_DIR / "output"
FIG_DIR = OUTPUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Show plots only when a window/notebook can display them
SHOW_PLOTS = matplotlib.get_backend().lower() != "agg"


def finish_plot(name):
    """FIX 5: save every figure to disk, then show it (if possible) and close it."""
    plt.savefig(FIG_DIR / f"{name}.png", dpi=150, bbox_inches="tight")
    if SHOW_PLOTS:
        plt.show()
    plt.close()


# 4. Load the CSV dataset
df = pd.read_csv(DATA_PATH)

# 5. Standardize column names
# FIX 6: handle both CSV versions (sepal_length  or  SepalLengthCm) automatically
def normalise(col):
    return col.strip().lower().replace("_", "").replace(" ", "").replace("cm", "")

NAME_MAP = {
    "sepallength": "SepalLengthCm", "sepalwidth": "SepalWidthCm",
    "petallength": "PetalLengthCm", "petalwidth": "PetalWidthCm",
    "species": "Species", "id": "Id",
}
df.columns = [NAME_MAP.get(normalise(c), c.strip()) for c in df.columns]

print("\nFirst five records:")
print(df.head())

# 6-9. Inspect the dataset
print("\nDataset shape (rows, columns):", df.shape)
print("\nColumn names:")
print(df.columns.tolist())
print("\nDataFrame information:")
df.info()
print("\nDescriptive statistics:")
print(df.describe())

# 10. Validate required target column
if "Species" not in df.columns:
    raise KeyError("Species column not found. Please check your CSV file.")

# 11. Species distribution
print("\nSpecies counts:")
print(df["Species"].value_counts())
print("\nSpecies proportions:")
print(df["Species"].value_counts(normalize=True).round(3))

# 12. Check missing values
print("\nMissing values by column:")
print(df.isnull().sum())
print("\nTotal missing cells:", int(df.isnull().sum().sum()))

# 13. Check duplicate rows
print("Exact duplicate rows:", int(df.duplicated().sum()))

# 14-15. Working copy, remove Id column if available
data = df.copy()
if "Id" in data.columns:
    data = data.drop(columns=["Id"])

# 16-17. Define and validate measurement features
feature_cols = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]
missing_features = [c for c in feature_cols if c not in data.columns]
if missing_features:
    raise KeyError(f"Required measurement columns are missing: {missing_features}")

# 18-20. Numeric conversion and missing-value handling
for col in feature_cols:
    data[col] = pd.to_numeric(data[col], errors="coerce")
print("\nMissing values after numeric conversion:")
print(data[feature_cols + ["Species"]].isnull().sum())
for col in feature_cols:
    if data[col].isnull().any():
        data[col] = data[col].fillna(data[col].median())

# 21. Remove records without species labels
data = data.dropna(subset=["Species"])

# FIX 7: clean species labels ("Iris-setosa" -> "setosa") so both CSV versions match
data["Species"] = data["Species"].astype(str).str.strip().str.replace("Iris-", "", regex=False)

# FIX 8: actually remove exact duplicate rows (they were only counted before)
before = len(data)
data = data.drop_duplicates().reset_index(drop=True)
print(f"\nDuplicate rows removed: {before - len(data)}")

# 22. Verify cleaned dataset
print("\nWorking dataset shape:", data.shape)
print("\nUnique species labels:")
print(sorted(data["Species"].unique()))

# 23. Mean measurements by species
print("\nMean measurements for each species:")
print(data.groupby("Species")[feature_cols].mean().round(2))

# 24. Species distribution plot
plt.figure()
sns.countplot(data=data, x="Species", order=sorted(data["Species"].unique()))
plt.title("Number of Samples per Iris Species")
plt.xlabel("Species")
plt.ylabel("Sample Count")
plt.xticks(rotation=15)
plt.tight_layout()
finish_plot("01_species_count")

# 25. Feature distribution histograms
for feature in feature_cols:
    plt.figure()
    sns.histplot(data=data, x=feature, hue="Species", kde=True, element="step")
    plt.title(f"Distribution of {feature} by Species")
    plt.xlabel(feature)
    plt.ylabel("Frequency")
    plt.tight_layout()
    finish_plot(f"02_hist_{feature}")

# 26. Boxplots for feature comparison
for feature in feature_cols:
    plt.figure()
    sns.boxplot(data=data, x="Species", y=feature)
    plt.title(f"{feature} by Species")
    plt.xticks(rotation=15)
    plt.tight_layout()
    finish_plot(f"03_box_{feature}")

# 27. Petal length vs petal width scatter plot
plt.figure()
sns.scatterplot(data=data, x="PetalLengthCm", y="PetalWidthCm",
                hue="Species", style="Species", s=75)
plt.title("Petal Length vs. Petal Width")
plt.tight_layout()
finish_plot("04_petal_scatter")

# 28. Correlation matrix
correlation = data[feature_cols].corr()
print("\nFeature correlation matrix:")
print(correlation.round(2))
plt.figure()
sns.heatmap(correlation, annot=True, cmap="coolwarm", vmin=-1, vmax=1, fmt=".2f")
plt.title("Correlation Between Iris Measurements")
plt.tight_layout()
finish_plot("05_correlation_heatmap")

# 29. Pair plot
# FIX 9: the title was cut off at the top; save with bbox_inches="tight"
g = sns.pairplot(data=data, vars=feature_cols, hue="Species", corner=True)
g.figure.suptitle("Pairwise Relationships in the Iris Dataset", y=1.02)
g.figure.savefig(FIG_DIR / "06_pairplot.png", dpi=150, bbox_inches="tight")
if SHOW_PLOTS:
    plt.show()
plt.close("all")

# 30. Save cleaned dataset (into the output folder)
OUTPUT_PATH = OUTPUT_DIR / "iris_cleaned.csv"
data.to_csv(OUTPUT_PATH, index=False)
print(f"\nCleaned dataset saved to: {OUTPUT_PATH}")
print(f"Figures saved to: {FIG_DIR}")

# 31. Final validation summary
print("\n========== VALIDATION SUMMARY ==========")
print("Total rows:", len(data))
print("Measurement features:", len(feature_cols))
print("Target column: Species")
print("Missing values:", int(data[feature_cols + ["Species"]].isnull().sum().sum()))
print("Duplicate rows:", int(data.duplicated().sum()))
print("\nSpecies distribution:")
print(data["Species"].value_counts())
print("\nDataset analysis completed successfully!")
