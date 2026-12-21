# Predicting Item Cancellations, Order Values and Daily Demand in Pakistani E-Commerce

This AIT302 Statistical Learning group project uses the same transaction records to make predictions at the item, order and daily levels. Each task compares a baseline with an improved model.

| Task | Prediction target | Models |
| --- | --- | --- |
| [1. Classification](Task1_Classification/) | Whether an item is canceled or completed | Linear Discriminant Analysis (LDA) and Logistic Regression |
| [2. Regression](Task2_Regression/) | The value of a returning customer's completed order in PKR (`grand_total`) | Multiple Linear Regression (MLR) and Random Forest |
| [3. Time series](Task3_TimeSeries/) | Daily order intake up to seven days ahead, counting each positive-total order once regardless of final status | ARIMA and SARIMAX with weekly seasonality and calendar indicators |

## Setup

Use Python 3.12 to 3.14 and install the packages in [requirements.txt](requirements.txt) from the repository root. The file gives minimum versions; the reference environment under Reproducibility lists the exact versions in which every notebook was checked.

```bash
python -m pip install -r requirements.txt
python -m jupyterlab
```

### Tested environments

Each member ran their notebooks on their own computer, so the saved outputs come from different environments.

| Notebooks | Environment of the saved outputs |
| --- | --- |
| General preprocessing | Python 3.14.8, pandas 3.x |
| Task 1: classification preprocessing and LDA | Not recorded in the notebook metadata; the preprocessing output format indicates pandas 3.x |
| Task 1: Logistic Regression and model comparison | Python 3.13.5 (Anaconda) |
| Task 2: regression preprocessing and Random Forest | Windows, Python 3.12.7 (Anaconda), NumPy 1.26.4, pandas 3.0.6, scikit-learn 1.6.1 |
| Task 2: MLR and model comparison | macOS, Python 3.13.13 |
| Task 3: all three notebooks | Windows 11, Python 3.13.5 (Anaconda), NumPy 2.1.3, pandas 2.2.3, statsmodels 0.14.4 |

**Reproducibility.** Every notebook was also re-run from a clean copy of this repository in one reference environment: Windows 11, Python 3.13.5 (Anaconda), NumPy 2.1.3, pandas 2.2.3, SciPy 1.15.3, scikit-learn 1.6.1, statsmodels 0.14.4, matplotlib 3.10.0 and seaborn 0.13.2. Sample counts, split dates and model rankings matched the saved outputs. Some metrics differed slightly, for example the Random Forest baseline test MAE (PKR 7,573.78 saved, 7,575.44 re-run) and the baseline LDA cross-validation ROC-AUC (0.8602 saved, 0.8601 re-run), because numerical results vary across hardware and software environments, even with fixed random seeds.

## Data and execution order

[General_Preprocessing](General_Preprocessing/) contains the raw and cleaned versions of [Pakistan's Largest E-Commerce Dataset](https://www.kaggle.com/datasets/zusmani/pakistans-largest-ecommerce-dataset). Use `cleaned_data.zip` directly, or extract the raw ZIP and run [01_General_Preprocessing](General_Preprocessing/01_General_Preprocessing.ipynb) to rebuild the cleaned CSV.

The three tasks are independent. Within each task, run the notebooks in order from their own folders.

### 1. Classification

Extract `classification_preprocessing_output.zip` inside `Task1_Classification/` so LDA can read the CSV files in `classification_preprocessing_output/`. Keep the ZIP in place for Logistic Regression and model comparison. Run the Logistic Regression baseline before the improvement notebook to refresh `baseline_reference.joblib`.

The supplied split is ready to use. To rebuild it, run [classification preprocessing](Task1_Classification/classification_preprocessing.ipynb), move the seven CSV files into `classification_preprocessing_output/` and zip that folder again.

1. [LDA](Task1_Classification/classification_LDA.ipynb)
2. [Logistic Regression baseline](Task1_Classification/Logistic_Regression/Logistic_Regression_Baseline.ipynb) → [improvement](Task1_Classification/Logistic_Regression/Logistic_Regression_Improvement_Comparison.ipynb)
3. [Model comparison](Task1_Classification/classification_compare.ipynb)

### 2. Regression

Regression preprocessing reads `General_Preprocessing/cleaned_data.zip` directly and creates the training and test sets shared by both models.

1. [Regression preprocessing](Task2_Regression/Regression_Preprocessing.ipynb)
2. [MLR baseline](Task2_Regression/MLR_Regression_Baseline.ipynb) → [improvement](Task2_Regression/MLR_Regression.ipynb)
3. [Random Forest baseline](Task2_Regression/Random_Forest_Regression_Baseline.ipynb) → [improvement](Task2_Regression/Random_Forest_Regression.ipynb)
4. [Model comparison](Task2_Regression/MLR_vs_Random_Forest.ipynb)

### 3. Time series

[01 — Preprocessing](Task3_TimeSeries/01_TimeSeries_Preprocessing.ipynb) → [02 — ARIMA baseline](Task3_TimeSeries/02_ARIMA_Baseline.ipynb) → [03 — SARIMAX and comparison](Task3_TimeSeries/03_SARIMAX_Improved.ipynb)

You can run 03 directly using the two CSV files in [Task3_TimeSeries_output/](Task3_TimeSeries/Task3_TimeSeries_output/). To regenerate them, run 01 for `daily_series.csv` and then 02 for `forecasts_validation_ARIMA.csv`.
