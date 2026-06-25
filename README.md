# Assignment 2: Applying ML Algorithms — Customer Personality Analysis

This repository contains my solution for **ML Assignment 2**, applying supervised
(regression, classification) and unsupervised (clustering) machine learning algorithms to the
[Customer Personality Analysis dataset](https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis)
from Kaggle.

## Contents

- `Assignment2_Applying_ML_Algorithms.ipynb` — the full analysis notebook (preprocessing, EDA,
  regression, classification, clustering).
- `data/marketing_campaign.csv` — the raw dataset (tab-separated).
- `requirements.txt` — Python dependencies.

## What the notebook does

1. **Data Preprocessing:** loads the raw CSV, median-imputes missing `Income`, engineers
   `Age`, `TotalSpending`, and `TotalChildren`, filters out unrealistic ages and zero-income
   rows, and encodes `Education` (ordinal) and `Marital_Status` (one-hot, top 4 + "Other").
2. **EDA:** distribution plots, an Income-vs-Spending scatter plot, and a correlation heatmap.
3. **Regression:** Linear Regression, Ridge Regression, and a Decision Tree Regressor are
   trained to predict `TotalSpending`, compared via MSE / RMSE / R².
4. **Classification:** Logistic Regression, KNN, and Random Forest are trained to predict
   `Response` (campaign acceptance), with attention to class imbalance and a discussion of
   which metric matters most.
5. **Clustering:** K-Means (with the elbow method to choose `k`) segments customers using
   `Income`, `Age`, `TotalSpending`, and `TotalChildren`, visualized in 2D via PCA, with a
   profile and description of each resulting segment.

## How to run

1. Clone this repository:
   ```bash
   git clone <your-repo-url>
   cd <your-repo-name>
   ```
2. (Recommended) create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate   # on Windows: venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Make sure `marketing_campaign.csv` is inside a `data/` folder in the project root (it's
   already included in this repo; if missing, download it from the
   [Kaggle dataset page](https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis)).
5. Launch Jupyter and run the notebook top to bottom:
   ```bash
   jupyter notebook Assignment2_Applying_ML_Algorithms.ipynb
   ```

## Notes

- Train/test splits use `random_state=42` throughout for reproducibility.
- Scalers and encoders are always `fit` on training data only and `transform`-ed onto test
  data, to avoid data leakage.
- All major modeling choices (why Ridge, why k=4, which metric matters for the imbalanced
  classification task, etc.) are explained in markdown cells directly above the relevant code.
