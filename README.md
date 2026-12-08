# Heart Disease Prediction using Machine Learning

**A Comparison of Baseline and Ensemble Models**

ARTI 308 - Machine Learning | Imam Abdulrahman Bin Faisal University

**Team members:** Dima Alabido, Halah Ghazi, and Hawra Almadeh.

## Overview

This project predicts whether a patient has heart disease from routine clinical measurements. We compare a baseline model, **Logistic Regression**, with an ensemble model, **Random Forest**, under one leakage-free evaluation protocol, so that the comparison between the two models is fair.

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
3. **Feature engineering** (notebook 03): two new features computed for each patient separately, so they do not leak information: `age_group` (under 40, 40-49, 50-59, 60 or more) and `maxhr_pct` (`MaxHR / (220 - Age)`, the proportion of the age-predicted maximum heart rate reached).
4. **Evaluation protocol** (notebooks 04 and 06), identical for both models:
   - Stratified 80/20 train/test split (734 training and 184 test patients, `random_state=42`).
   - Median imputation, standard scaling and one-hot encoding are fitted on the training data only, inside a scikit-learn `Pipeline`, and then applied to the test set.
   - Hyperparameters are tuned with `GridSearchCV` on the training set only, using stratified 5-fold cross-validation and ROC-AUC as the selection metric. The test set is not used for tuning.
   - Metrics on the test set: accuracy, precision, recall, F1-score and ROC-AUC, plus the confusion matrix and the cross-validation scores.
5. **Model comparison** (notebook 08): the results of both models are collected from `outputs/` and compared.

## Models

| Model | Type | Why it was chosen | Tuned parameters |
|---|---|---|---|
| Logistic Regression | Baseline | Simple, interpretable (coefficients as odds ratios), standard clinical baseline | `C` |
| Random Forest | Ensemble | Captures non-linear relationships and feature interactions, reduces overfitting by averaging many trees | `n_estimators`, `max_depth`, `min_samples_leaf`, `max_features` |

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
│   ├── 06_random_forest.ipynb
│   └── 08_model_comparison.ipynb
├── outputs/                               # metrics saved by notebooks 04 and 06
├── requirements.txt
└── README.md
```

## How to run

1. Install the requirements:

   ```
   pip install -r requirements.txt
   ```

2. Open the notebooks from the `notebooks` folder and run them in this order: `01`, `02`, `03`, `04`, `06`, `08`. Notebook 03 creates `data/processed/heart_features.csv`, and notebooks 04 and 06 save their metrics in `outputs/`, which notebook 08 reads.

## Results

Test-set results (184 patients) are saved in `outputs/` and compared in notebook 08.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | TBD | TBD | TBD | TBD | TBD |
| Random Forest | 0.875 | 0.869 | 0.912 | 0.890 | 0.926 |

The Random Forest uses `n_estimators=300`, `max_depth=10`, `min_samples_leaf=5` and `max_features=log2` (best cross-validated ROC-AUC 0.931).

## Limitations

- The dataset is small (918 patients) and the test set has only 184 patients, so small differences between the models can be due to chance.
- A single train/test split is used; the cross-validation scores give a more stable picture.
- The cross-validation scores after tuning are slightly optimistic, because they use the same training data that was used for tuning.
