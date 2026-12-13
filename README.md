# Airline Passenger Satisfaction Analysis ✈️

Can machine learning predict whether an airline passenger will be satisfied? Yes — a tuned XGBoost model predicts it with **96.2% accuracy** (5-fold cross-validation).

**Dashboard:** `index.html` + `images/` in this repo — not yet live on Pages (see Screenshot section).
**Notebook:** `airline_analysis.ipynb` in this repo

## 📜 Project Overview

This project works through a survey of **103,904 airline passengers** end to end: cleaning the data, exploring what drives satisfaction, and training five classifiers to predict it. The single biggest finding is that **Online boarding alone carries 39.1% of the predictive weight** — the boarding experience is the biggest lever on satisfaction.

## 📊 Data Source

- **File:** `Airline_data.csv` in this repo
- **Size:** 103,904 passengers, 25 columns to start, **23 features** after cleaning (18 numerical + 5 categorical)
- **Features:** service ratings (inflight wifi, food and drink, seat comfort, online boarding, cleanliness and more), trip details (age, flight distance, class, customer type, type of travel), and delay columns
- **Target:** satisfaction (satisfied / neutral or dissatisfied)

## 🎯 Problem Statement and Project Goal

Airlines collect detailed service ratings, but it is not obvious which ones actually drive satisfaction, or whether satisfaction can be predicted from them. The goal was to find the drivers, compare models honestly on the same test set, and tune the best one — so the result is a ranked list of what to fix first, not just an accuracy number.

## 🧹 Data Cleaning and Transformation

- Dropped the row-index and id columns, leaving 23 features.
- **Missing values:** only Arrival Delay in Minutes had gaps — filled with the column mean, leaving 0 missing values.
- **Encoding and scaling:** categorical columns label-encoded; Age, Flight Distance, and both delay columns standardized.
- **Train / test split:** 75% train, 25% test (**25,976 passengers**), stratified so both sets keep the same satisfied / dissatisfied mix.
- **Exploration:** correlation heatmap across all numerical columns, distributions of all 5 categorical columns, box plots and density plots for all 18 numerical columns, and satisfaction broken down by gender, customer type, type of travel, and class. Delay columns are heavily skewed — most flights are on time, with a long tail of long delays.

## 🗄️ Data Modeling

Five classifiers trained on the same split to predict satisfaction:

| Model | Test accuracy |
|---|---|
| Logistic Regression | 88% |
| Decision Tree | 94% |
| Random Forest | 96% |
| **XGBoost (tuned)** | **96.2% (5-fold CV)** |
| AdaBoost | 93% |

XGBoost won, then was tuned with GridSearchCV (**162 combinations, 3-fold**) and confirmed with 5-fold cross-validation.

**Tuned XGBoost:** n_estimators 150, learning rate 0.1, max depth 5, subsample 0.6, colsample_bytree 1.0. GridSearchCV best score 96.1%. 5-fold CV scores 96.0% – 96.4%, mean 96.2%, standard deviation 0.0014 — stable across folds, not a lucky split.

## 📈 KPIs and Model Results

Top drivers from the tuned XGBoost model (feature importance):

| Feature | Importance |
|---|---|
| Online boarding | 39.1% |
| Type of Travel | 11.9% |
| Inflight wifi service | 7.9% |
| Class | 5.2% |
| Checkin service | 4.6% |
| Customer Type | 4.6% |
| Inflight entertainment | 4.1% |
| On-board service | 3.8% |
| Leg room service | 3.1% |
| Baggage handling | 2.7% |

Business travelers and higher classes skew satisfied, while the pattern is flatter across gender.

## 📸 Dashboard Screenshot

The full one-page dashboard — heatmap, distributions, box and density plots, satisfaction breakdowns, model table, and feature importance — is in this repo as `index.html` with charts in `images/`. It is **not live yet**: checked 2026-11-05, https://sugunagar.github.io/airline-analysis/ shows the repo README instead of the dashboard, and `images/heatmap.png` returns 404. To make it live, upload `index.html` + `images/` to the repo root and enable Pages, then restore the live link here.

## 🛠 Tech Stack

Python, Pandas, Seaborn, Scikit-learn, XGBoost, Jupyter Notebook

## How to Run

1. Clone the repository:
   ```
   git clone https://github.com/sugunagar/airline-analysis.git
   ```
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Open `airline_analysis.ipynb` in Jupyter and run the cells in order.

## Author

Suguna Garmidi — Data Analyst / BI Analyst
Portfolio: https://glistening-pure-space-folio.base44.app/
