# Error Report - Iris Dataset Analysis Project

Dataset: Iris (Kaggle, https://www.kaggle.com/datasets/uciml/iris)
Code: iris_dataset_analysis.py (original) -> iris_dataset_analysis_corrected.py (fixed)

| # | Issue | Type | Evidence | Fix |
|---|-------|------|----------|-----|
| 1 | `__file__` is not defined in Jupyter/Colab | Path error | Reproduced: `NameError: name '__file__' is not defined` | try/except NameError, fall back to `Path.cwd()` |
| 2 | File must be exactly `Iris.csv` beside the script; `iris.csv` fails on Linux/Colab (case-sensitive) | Dataset path / file name | Reproduced: `FileNotFoundError: Dataset not found` | Search script folder, `data/`, `/content` and several name spellings; list searched paths in the error |
| 3 | Libraries not checked, no requirements.txt | Missing dependency | Found by reading code | Check packages at start with a clear `pip install` message; added requirements.txt |
| 4 | Column names / species labels depend on CSV version (`sepal_length` vs `SepalLengthCm`, `setosa` vs `Iris-setosa`) | Incorrect file format | Reproduced with Kaggle-format CSV: labels stayed `Iris-setosa` | Normalize column names; strip `Iris-` prefix |
| 5 | Figures never saved; `plt.show()` needs a window | Missing output | Reproduced: 0 PNG files after a run | `savefig()` into `output/figures`, then show |
| 6 | Output folder not defined/created | Missing output directory | Found by reading code | `mkdir(parents=True, exist_ok=True)` |
| 7 | Duplicate row counted but not removed | Data quality | Output: `Exact duplicate rows: 1` | `drop_duplicates()` (149 rows remain) |
| 8 | Pair-plot title cut off | Plot bug | Visible in original figure | Save with `bbox_inches="tight"` |

Broken links / external references: none found (the script contains no URLs).
Not fixable: Iris.csv must still be downloaded manually from Kaggle.
