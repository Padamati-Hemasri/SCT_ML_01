# 🏠 House Price Prediction — Linear Regression

Machine Learning Internship — Task 01

Predicts home sale price from three features:

- `GrLivArea` — living area, above ground (sq ft)
- `BedroomAbvGr` — number of bedrooms
- `TotalBath` — number of bathrooms (`FullBath + 0.5 × HalfBath`)

## Dataset

Ames Housing dataset — "House Prices: Advanced Regression Techniques"
(1,460 rows). File: `data/train.csv`.

## Technologies

Python 3.13 · pandas · NumPy · scikit-learn · matplotlib · seaborn · Streamlit · Plotly · joblib

(see `requirements.txt` for versions)

## Workflow

1. Import libraries
2. Load and explore the dataset
3. Check for missing data; engineer `TotalBath`
4. EDA — distributions, scatter plots, correlation heatmap
5. Select features
6. Train/test split (80/20)
7. Train the linear regression model
8. Evaluate — R², Adjusted R², RMSE, MAE, MAPE
9. Analyze — actual vs. predicted, residuals, coefficient interpretation
10. Save the model and artifacts
11. Conclusion & limitations

Full code in [`house_price_analysis.ipynb`](house_price_analysis.ipynb).

## Model Performance

| Metric | Value |
|---|---|
| R² (train) | 0.562 |
| **R² (test)** | **0.629** |
| Adjusted R² (test) | 0.625 |
| RMSE (test) | $53,372 |
| MAE (test) | $36,570 |
| MAPE (test) | 22.96% |
| Rows used | 1,460 (1,168 train / 292 test) |

`SalePrice = 56,863 + 100.64 × GrLivArea − 26,646 × BedroomAbvGr + 27,083 × TotalBath`

## Visualizations

![Actual vs Predicted](assets/actual_vs_predicted.png)
![Residual Plot](assets/residual_plot.png)
![Correlation Heatmap](assets/correlation_heatmap.png)

## Dashboard

`app.py` — Streamlit, 4 tabs:

- **Prediction Breakdown** — live estimate, waterfall chart, auto-logged trend line
- **Explore Data** — filterable scatter plots, correlation heatmap, distributions
- **Model Performance** — actual vs. predicted, residuals, standardized coefficients (test set only)
- **Saved Scenarios** — save and compare predictions side by side

## Project Structure

```
house-price-ml/
├── data/train.csv
├── model/                       trained model + predictions (pre-generated)
├── assets/                      chart PNGs used above
├── house_price_analysis.ipynb
├── app.py
├── requirements.txt
└── .streamlit/config.toml
```

## Setup

```bash
python -m venv venv
# Windows: .\venv\Scripts\Activate.ps1
# macOS/Linux: source venv/bin/activate

pip install -r requirements.txt
```

Run `house_price_analysis.ipynb` (Run All) to regenerate `model/`, or skip
straight to the dashboard since `model/` is already included.

```bash
streamlit run app.py
```
