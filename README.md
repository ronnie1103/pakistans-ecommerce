# Predicting Item Cancellations, Order Values and Daily Demand in Pakistani E-Commerce

This AIT302 Statistical Learning group project uses the same transaction records to make predictions at the item, order and daily levels. Each task compares a baseline with an improved model.

| Task | Prediction target | Models |
| --- | --- | --- |
| [1. Classification](Task1_Classification/) | Whether an item is canceled or completed | Linear Discriminant Analysis (LDA) and Logistic Regression |
| [2. Regression](Task2_Regression/) | The value of a returning customer's completed order in PKR (`grand_total`) | Multiple Linear Regression (MLR) and Random Forest |
| [3. Time series](Task3_TimeSeries/) | Daily order intake up to seven days ahead, counting each positive-total order once regardless of final status | ARIMA and SARIMAX with weekly seasonality and calendar indicators |

## Setup

Use Python 3.13 and install the packages in [requirements.txt](requirements.txt) from the repository root.

```bash
python -m pip install -r requirements.txt
python -m jupyterlab
```

**Reproducibility.** Model results may vary slightly across computers due to differences in hardware and software environments, even with fixed random seeds. Sample counts and split dates should remain the same when using the supplied data.

## Data and execution order

[General_Preprocessing](General_Preprocessing/) contains the raw and cleaned versions of [Pakistan's Largest E-Commerce Dataset](https://www.kaggle.com/datasets/zusmani/pakistans-largest-ecommerce-dataset). Use `cleaned_data.zip` directly, or extract the raw ZIP and run [01_General_Preprocessing](General_Preprocessing/01_General_Preprocessing.ipynb) to rebuild the cleaned CSV.

The three tasks are independent. Within each task, run the notebooks in order from their own folders.

### 1. Classification

Extract `classification_preprocessing_output.zip` in `Task1_Classification/` for LDA. Keep the ZIP for Logistic Regression and the comparison notebook. To rebuild the split, see [classification preprocessing](Task1_Classification/classification_preprocessing.ipynb) and the [classification notes](Task1_Classification/readme_classification_preprocessing.md).

1. [LDA](Task1_Classification/classification_LDA.ipynb)
2. [Logistic Regression baseline](Task1_Classification/Logistic_Regression/Logistic_Regression_Baseline.ipynb) → [improvement](Task1_Classification/Logistic_Regression/Logistic_Regression_Improvement_Comparison.ipynb)
3. [Model comparison](Task1_Classification/classification_compare.ipynb)

### 2. Regression

If preprocessing cannot find the shared data, copy `General_Preprocessing/cleaned_data.zip` into `Task2_Regression/`. See the [regression notes](Task2_Regression/README_Regression_Preprocessing.md).

1. [Regression preprocessing](Task2_Regression/Regression_Preprocessing.ipynb)
2. [MLR baseline](Task2_Regression/MLR_Regression_Baseline.ipynb) → [improvement](Task2_Regression/MLR_Regression.ipynb)
3. [Random Forest baseline](Task2_Regression/Random_Forest_Regression_Baseline.ipynb) → [improvement](Task2_Regression/Random_Forest_Regression.ipynb)
4. [Model comparison](Task2_Regression/MLR_vs_Random_Forest.ipynb)

### 3. Time series

[01 — Preprocessing](Task3_TimeSeries/01_TimeSeries_Preprocessing.ipynb) → [02 — ARIMA baseline](Task3_TimeSeries/02_ARIMA_Baseline.ipynb) → [03 — SARIMAX and comparison](Task3_TimeSeries/03_SARIMAX_Improved.ipynb)
