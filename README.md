# Heart Disease Prediction using Machine Learning

**A Comparison of Baseline and Ensemble Models**

ARTI 308 - Machine Learning | Imam Abdulrahman Bin Faisal University

**Team members:** Dima Alabido, Halah Ghazi, and Hawra Almadeh.

## Overview

This project predicts whether a patient has heart disease from routine clinical measurements. We compare two baseline models, **Logistic Regression** and **Decision Tree**, with two ensemble models, **Random Forest** and **XGBoost**, under one leakage-free evaluation protocol, so that the comparison between the models is fair.

Many earlier studies on this dataset cleaned or balanced the data before splitting it into training and test sets, which can leak information into the test set and inflate the scores. In this project the data is split first, and all the learning steps use the training data only.

## Dataset

[Heart Failure Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction) (Kaggle, fedesoriano, 2021).

- 918 patients, 11 input features and 1 target (`HeartDisease`: 1 = heart disease, 0 = normal).
- 508 patients with heart disease and 410 without, so the classes are nearly balanced.
- The data combines five sources: Cleveland, Hungarian, Long Beach VA, Switzerland and Statlog.
- Check the license on the dataset's Kaggle page before reusing the data.

## Methodology

1. **EDA** of the raw data (notebook 01).
2. **Preprocessing** (notebook 02): no duplicates were found, impossible zero values in `Cholesterol` and `RestingBP` are converted to missing values, and the outliers are kept because extreme values can be real, high-risk patients.
3. **Feature engineering** (notebook 03): two new features computed for each patient separately, so they do not leak information: `age_group` (under 40, 41-50, 51-60, over 60; the labels in the data are `under_40`, `40_49`, `50_59` and `60_plus`, and the bins include their upper limit) and `maxhr_pct` (`MaxHR / (220 - Age)`, the proportion of the age-predicted maximum heart rate reached). This gives 13 input features.
4. **Initial models** (notebooks 04 to 07), identical for the four models:
   - Stratified 80/20 train/test split (734 training and 184 test patients, `random_state=42`).
   - Median imputation, standard scaling and one-hot encoding are fitted on the training data only, inside a scikit-learn `Pipeline`, and then applied to the test set.
   - Hyperparameters are tuned with `GridSearchCV` on the training set only, using stratified 5-fold cross-validation and ROC-AUC as the selection metric. The test set is not used for tuning.
5. **Model comparison** (notebook 08): the initial results (5-fold tuning) of the four models are collected from `outputs/` and compared.
6. **Feature selection and final models** (notebook 09): the 13 features are ranked by their correlation with the target (computed on the training set) and halved (13, 6, 3, 1). Each subset is evaluated with 10-fold cross-validation. All 13 features gave the best result, so the models are tuned again with 10-fold cross-validation on all 13 features and evaluated once on the test set. These are the final results of the project.

## Models

| Model | Type | Tuned parameters (final, notebook 09) |
|---|---|---|
| Logistic Regression | Baseline | `C` |
| Decision Tree | Baseline | `max_depth` |
| Random Forest | Ensemble | `n_estimators`, `max_depth` |
| XGBoost | Ensemble | `learning_rate`, `max_depth` |

## Repository structure

```
Heart-Disease-Prediction/
├── data/
│   ├── raw/heart.csv                      # original dataset
│   └── processed/
│       ├── heart_clean.csv                # after notebook 02
│       └── heart_features.csv             # after notebook 03 (with the new features)
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_logistic_regression.ipynb
│   ├── 05_decision_tree.ipynb
│   ├── 06_random_forest.ipynb
│   ├── 07_xgboost.ipynb
│   ├── 08_model_comparison.ipynb
│   └── 09_feature_selection.ipynb         # feature selection, final tuning and final test results
├── outputs/                               # saved metrics, tables and figures
├── requirements.txt
└── README.md
```

## How to run

1. Install the requirements:

   ```
   pip install -r requirements.txt
   ```

2. Open the notebooks from the `notebooks` folder and run them in this order: `01`, `02`, `03`, `04`, `05`, `06`, `07`, `08`, `09`. Notebook 03 creates `data/processed/heart_features.csv`, notebooks 04 to 07 save their metrics in `outputs/`, notebook 08 reads them, and notebook 09 saves the final results in `outputs/` (`final_test_results.csv`, `selected_features_results.csv`, `optimum_params.csv`).

## Results

### Final test results (notebook 09, 184 test patients, all 13 features)

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.8859 | 0.8932 | 0.9020 | 0.8976 | 0.9334 |
| Decision Tree | 0.8207 | 0.8557 | 0.8137 | 0.8342 | 0.8925 |
| Random Forest | 0.8859 | 0.8785 | 0.9216 | 0.8995 | 0.9260 |
| XGBoost | 0.8750 | 0.8692 | 0.9118 | 0.8900 | 0.9184 |

Final parameters (best 10-fold cross-validated ROC-AUC): Logistic Regression `C=0.1` (0.9200), Decision Tree `max_depth=3` (0.9071), Random Forest `n_estimators=300` and `max_depth=6` (0.9307), XGBoost `learning_rate=0.05` and `max_depth=3` (0.9290).

### Initial results (notebooks 04 to 07, 5-fold tuning)

These come from the first tuning round, which used 5-fold cross-validation, and are compared in notebook 08. Only Logistic Regression and Random Forest changed in the second round (final tuning in notebook 09), because their best parameters changed: Logistic Regression `C=1` and Random Forest `max_depth=10`, `min_samples_leaf=5`, `max_features=log2` in the first round.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.886 | 0.901 | 0.892 | 0.897 | 0.934 |
| Decision Tree | 0.821 | 0.856 | 0.814 | 0.834 | 0.892 |
| Random Forest | 0.875 | 0.869 | 0.912 | 0.890 | 0.926 |
| XGBoost | 0.875 | 0.869 | 0.912 | 0.890 | 0.918 |

## Limitations

- The dataset is small (918 patients) and the test set has only 184 patients, so small differences between the models can be due to chance. One patient changes the accuracy by about 0.5 percentage points.
- A single train/test split is used; the cross-validation scores give a more stable picture.
- The cross-validation scores after tuning are slightly optimistic, because they use the same training data that was used for tuning.
- The threshold analysis in notebook 09 (thresholds 0.3 to 0.6) is computed on the test set, so it is an exploratory what-if analysis and not a tuned result.
