# Predictive Maintenance & Machine Failure Detection

An end-to-end Machine Learning project that predicts industrial machine failures using sensor data from the **AI4I 2020 Predictive Maintenance Dataset**.

## 1. Project Overview
Unexpected machine failures can cause production downtime and financial losses in industries. This project develops a predictive maintenance system that identifies machines at risk of failure using historical sensor readings and machine learning techniques.

The objective is to help maintenance teams identify potential failures early and make better maintenance decisions.

## 2. Dataset Information
- **Dataset:** AI4I 2020 Predictive Maintenance Dataset
- **Total Records:** 10,000
- **Features:** 14 original columns
- **Target Variable:** Machine failure
- **Failure Rate:** 3.39%
- **Healthy Machines:** 96.61%

## 3. Project Workflow
1. Data Loading and Initial Inspection
2. Data Cleaning and Quality Checks
3. Exploratory Data Analysis (EDA)
4. Feature Engineering
5. Train-Test Split and Preprocessing
6. PCA and DBSCAN Anomaly Detection
7. Supervised Machine Learning
8. Model Evaluation and Threshold Tuning
9. Feature Importance Analysis
10. Model Serialization using Joblib

## 4. Feature Engineering
Created three physics-based features to capture mechanical relationships:
- **`Temp_diff`:** Difference between process temperature and air temperature (`Process temperature [K] - Air temperature [K]`).
- **`Power_W`:** Mechanical power calculated using torque and rotational speed (`Torque [Nm] * (Rotational speed [rpm] * 2 * pi / 60)`).
- **`Wear_Torque`:** Combination of tool wear and torque (`Tool wear [min] * Torque [Nm]`) to identify mechanical stress.

## 5. Machine Learning Models
Three supervised learning algorithms were implemented:
- Logistic Regression
- Random Forest
- Gradient Boosting

Additionally, **PCA** and **DBSCAN** were used for unsupervised analysis and anomaly detection.

## 6. Model Performance
The models were evaluated using **Precision**, **Recall**, **F1-score**, **PR-AUC**, and **ROC-AUC** because the dataset is highly imbalanced.

### Gradient Boosting – Best Overall Performance (Default 0.50 Threshold)

| Metric | Score |
| :--- | :--- |
| Precision | **1.000** |
| Recall | **0.794** |
| F1-Score | **0.885** |
| PR-AUC | **0.901** |
| ROC-AUC | **0.987** |

The Gradient Boosting model detected **54 out of 68** actual machine failures with **0 false alarms** on the held-out test set.

## 7. Feature Importance
All three engineered physics-based features became the **top three predictors** in the Gradient Boosting model:
1. **`Power_W`** – **27.4%**
2. **`Temp_diff`** – **26.1%**
3. **`Wear_Torque`** – **25.1%**

Together, they drive **~78.6%** of the model's failure predictions.

## 8. Threshold Optimization
Different probability thresholds were tested to balance missed failures and false alarms:
- **0.20 Threshold (Safety-First):** Higher recall (**85.3%**), catching **58/68** failures (10 missed, 9 false alarms).
- **0.30 Threshold (Balanced Winner):** Best overall F1-score (**0.891**), catching **57/68** failures (11 missed, only 3 false alarms).
- **0.50 Threshold (Default):** Perfect precision (**1.000**, **0** false alarms) and **F1 = 0.885** (14 missed failures).

## 9. Technologies Used
- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- PCA
- DBSCAN
- Joblib
- Google Colab

## 10. Model Deployment Preparation
The complete Gradient Boosting pipeline, including preprocessing and the trained model, was saved using Joblib.

- **Saved Model:** `PredictiveMaintenance_GB.joblib`

The serialized pipeline can be reused for predictions without manually repeating the preprocessing steps.

## 11. Future Improvements
- Develop a FastAPI backend for real-time predictions.
- Build a Streamlit dashboard for machine failure monitoring.
- Integrate live sensor data.
- Extend the project to predict individual machine failure types (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`).

---

**Project Goal:** Reduce unexpected machine downtime through data-driven predictive maintenance.
