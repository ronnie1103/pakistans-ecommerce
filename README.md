# Predicting Item Cancellations, Order Values and Daily Demand in Pakistani E-Commerce

This AIT302 Statistical Learning group project uses the same transaction records to make predictions at the item, order and daily levels. Each task compares a baseline with an improved model.

| Task | Prediction target | Models |
| --- | --- | --- |
| [1. Classification](Task1_Classification/) | Whether an item is canceled or completed | Linear Discriminant Analysis (LDA) and Logistic Regression |
| [2. Regression](Task2_Regression/) | The value of a returning customer's completed order in PKR (`grand_total`) | Multiple Linear Regression (MLR) and Random Forest |
| [3. Time series](Task3_TimeSeries/) | Daily order intake up to seven days ahead, counting each positive-total order once regardless of final status | ARIMA and SARIMAX with weekly seasonality and calendar indicators |

## Setup

Use Python 3.12 to 3.14 and install the packages in [requirements.txt](requirements.txt) from the repository root.

```bash
python -m pip install -r requirements.txt
python -m jupyterlab
```

### Tested environments

| Task | Python versions |
| --- | --- |
| General preprocessing | 3.14 |
| Task 1. Classification | 3.13 |
| Task 2. Regression | 3.12, 3.13 |
| Task 3. Time series | 3.13 |

**Reproducibility.** Results may vary slightly across computers and software versions, even with fixed random seeds.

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
