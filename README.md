# Diamonds Price Prediction

An end-to-end ML regression project predicting diamond prices based on physical dimensions and quality metrics.

## Key Highlights

* **Dataset:** 53,940 diamonds with 10 features (`carat`, `cut`, `color`, `clarity`, dimensions, etc.).
* **EDA & Feature Engineering:** Revealed `carat` and physical dimensions (`x`, `y`, `z`) as primary price drivers. Created `price_per_carat` for analysis (excluded from training to prevent target leakage).
* **Models Evaluated:** CatBoostRegressor, XGBRegressor, and RandomForestRegressor.

## Results

CatBoost outperformed the other models on the test set:

| Model | MAE ($) | RMSE ($) | R² |
| --- | --- | --- | --- |
| **CatBoost** | **269.64** | **520.62** | **0.983** |
| XGBoost | 276.60 | 543.91 | 0.981 |
| Random Forest | 277.05 | 556.67 | 0.981 |

## Interpretability & Explainability

* **Feature Importance & SHAP:** Confirmed that `carat`, `y` dimension, and `clarity` have the strongest impact on predictions.
* **SHAP Waterfall Plots:** Used for local explanations to show how individual features shift predictions from the base value.

## Pipeline & Next Steps

**Pipeline:** Data Cleaning $\rightarrow$ EDA $\rightarrow$ Feature Engineering $\rightarrow$ Benchmarking $\rightarrow$ SHAP Interpretation.

**Next Steps:** Containerize the model with **Docker** and serve predictions via a **FastAPI** REST interface.

## Tools
* Pandas  
* CatBoost, RandomForest, XGBoost  
* Scikit-Learn  
* Numpy  
* Matplotlib  
* SHAP

## Dataset Source
The dataset comes with Seaborn library.

## Author Erick