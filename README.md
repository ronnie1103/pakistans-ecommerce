# Statistical Learning on Pakistan's Largest E-Commerce Dataset

AIT302 Statistical Learning group project. One dataset of e-commerce orders is analysed in three tasks:

| Task | Question | Models |
|---|---|---|
| Task 1: Classification | Will an order item be completed or cancelled? | Linear Discriminant Analysis (LDA) and Logistic Regression, each as a baseline and an enhanced version, then compared |
| Task 2: Regression | How much will a returning customer spend on an order (`grand_total`)? | Multiple Linear Regression (MLR) and Random Forest Regression, each as a baseline and an enhanced version, then compared |
| Task 3: Time series | How many orders will be placed per day? | ARIMA as the baseline; SARIMAX with weekly seasonality and calendar effects as the enhancement |

## Dataset

- Source: [Pakistan's Largest E-Commerce Dataset](https://www.kaggle.com/datasets/zusmani/pakistans-largest-ecommerce-dataset) on Kaggle (Zeeshan-ul-hassan Usmani).
Both data files are in `General_Preprocessing/`:

- `Pakistan Largest Ecommerce Dataset.zip` holds the raw Kaggle file `Pakistan Largest Ecommerce Dataset.csv`: 1,048,575 rows x 26 columns, of which 464,051 rows and 5 columns are empty. It is zipped because the CSV (101.6 MiB) exceeds GitHub's 100 MiB file limit.
- `cleaned_data.zip` holds `cleaned_data.csv`, the output of `01_General_Preprocessing.ipynb`: 584,524 item rows x 21 columns, July 2016 to August 2018. All three tasks read this file from `General_Preprocessing/` directly, so it does not need to be extracted. If `cleaned_data.csv` is present there (after running step 0), the tasks use the CSV instead.

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── General_Preprocessing/
│   ├── 01_General_Preprocessing.ipynb           raw data -> cleaned_data.csv
│   ├── Pakistan Largest Ecommerce Dataset.zip   raw data
│   └── cleaned_data.zip                         cleaned data shared by all tasks
├── Task1_Classification/
│   ├── classification_preprocessing.ipynb
│   ├── classification_preprocessing_output.zip   train/test split used by the models
│   ├── classification_LDA.ipynb
│   ├── LDA_output.zip                             LDA results used by classification_compare
│   ├── Logistic_Regression/
│   │   ├── Logistic_Regression_Baseline.ipynb
│   │   ├── Logistic_Regression_Improvement_Comparison.ipynb
│   │   └── Logistic_Regression_results/
│   ├── classification_compare.ipynb
│   └── readme_classification_preprocessing.md
├── Task2_Regression/
│   ├── Regression_Preprocessing.ipynb
│   ├── MLR_Regression_Baseline.ipynb
│   ├── MLR_Regression.ipynb
│   ├── Random_Forest_Regression_Baseline.ipynb
│   ├── Random_Forest_Regression_Reproducible.ipynb
│   ├── MLR_vs_Random_Forest.ipynb
│   └── README_Regression_Preprocessing.md
└── Task3_TimeSeries/
    ├── Task3_01_TimeSeries_Preprocessing.ipynb
    ├── Task3_02_ARIMA_Baseline.ipynb
    └── Task3_03_SARIMAX_Improved.ipynb
```

## Environment

Install the tested versions with:

```bash
python -m pip install -r requirements.txt
```

scikit-learn 1.6 or later is required.

## How to run

Every notebook reads and writes files relative to its own folder. Jupyter does this by default when you open a notebook. Run the steps below in order; within a step, run the notebooks top to bottom with **Restart & Run All**.

| Step | Folder | Before running | Notebooks, in order | Main outputs |
|---|---|---|---|---|
| 0 (optional) | `General_Preprocessing/` | Extract `Pakistan Largest Ecommerce Dataset.zip` here. | `01_General_Preprocessing` | `cleaned_data.csv`, identical to the one in `cleaned_data.zip`, so this step can be skipped. |
| 1 | `Task1_Classification/` | After `classification_preprocessing`, extract `classification_preprocessing_output.zip` in this folder. | `classification_preprocessing` → `classification_LDA` → `Logistic_Regression/Logistic_Regression_Baseline` → `Logistic_Regression/Logistic_Regression_Improvement_Comparison` → `classification_compare` | `LDA_output/`, `Logistic_Regression/Logistic_Regression_results/`, `figures/` |
| 2 | `Task2_Regression/` | Nothing. | `Regression_Preprocessing` → `MLR_Regression_Baseline` → `MLR_Regression` → `Random_Forest_Regression_Baseline` → `Random_Forest_Regression_Reproducible` → `MLR_vs_Random_Forest` | `regression_train.csv`, `regression_test.csv`, `outputs/`, `outputs_reproducible/` |
| 3 | `Task3_TimeSeries/` | Nothing. | `Task3_01_TimeSeries_Preprocessing` → `Task3_02_ARIMA_Baseline` → `Task3_03_SARIMAX_Improved` | `Task3_TimeSeries_output/daily_series.csv` from 01 and `Task3_TimeSeries_output/forecasts_validation_ARIMA.csv` from 02. Results and figures appear in the notebooks. |

The three tasks are independent of each other, so they can be run in any order once their step's preparation is done. On the test machine the whole sequence took 10 to 15 minutes; `Random_Forest_Regression_Reproducible` takes the longest (5 to 10 minutes).

Task 1 and Task 2 include additional notes in `readme_classification_preprocessing.md` and `README_Regression_Preprocessing.md` respectively.
