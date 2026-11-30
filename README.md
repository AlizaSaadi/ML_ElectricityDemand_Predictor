# ML Electricity Demand Predictor

[![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logoColor=white&logo=python)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-000000?style=flat&logoColor=white&logo=flask)](https://flask.palletsprojects.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logoColor=white&logo=scikitlearn)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-337AB7?style=flat)](https://xgboost.ai/)
[![pandas](https://img.shields.io/badge/pandas-150458?style=flat&logoColor=white&logo=pandas)](https://pandas.pydata.org/)
[![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat&logoColor=white&logo=numpy)](https://numpy.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat)](https://matplotlib.org/)
[![Seaborn](https://img.shields.io/badge/Seaborn-3776AB?style=flat)](https://seaborn.pydata.org/)

A machine learning-powered web application that forecasts hourly electricity demand across multiple U.S. cities. It combines time series forecasting (XGBoost) with weather-demand clustering (KMeans) to reveal demand patterns, and serves the results through an interactive Flask dashboard.

## Table of Contents

- [Features](#features)
- [Dataset](#dataset)
- [How It Works](#how-it-works)
- [Tech Stack](#tech-stack)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Dashboard Visualizations](#dashboard-visualizations)
- [License](#license)

## Features

- Hourly electricity demand forecasting using XGBoost
- Weather-demand pattern clustering with KMeans
- Time series feature engineering (lag, rolling, cyclical encoding)
- Interactive dashboard for input selection, forecasts, clustering results, and model performance

## Dataset

The dataset, sourced from Kaggle, includes:

- **Datetime** — timestamp of the observation
- **City** — identifier for the U.S. city
- **Demand (MW)** — electricity demand in megawatts
- **Weather variables** — temperature, humidity, wind speed, pressure, etc.

## How It Works

```mermaid
flowchart LR
    A[Raw CSV data\ndemand + weather] --> B[Feature engineering\nlag, rolling stats, cyclical encoding]
    B --> C[Temporal train/test split]
    C --> D[XGBoost Regressor\n+ GridSearchCV / TimeSeriesSplit]
    C --> E[Naive baseline\nprevious-hour demand]
    B --> F[KMeans clustering\non demand + weather features]
    F --> G[PCA projection\n2D visualization]
    D --> H[Flask web app]
    E --> H
    G --> H
    H --> I[Interactive dashboard\nforecast + cluster plots + metrics]
```

**Preprocessing**
- Numerical missing values imputed with the median; categorical with the most frequent value
- Extracted hour, day of week, and month; sine/cosine transforms for cyclic features (hour, month)
- Lag features (e.g. previous-hour demand) and rolling mean/std statistics

**Forecasting model**
- Model: `XGBRegressor`, compared against a naive (previous-hour) baseline
- Validation: `TimeSeriesSplit`
- Hyperparameter tuning: `GridSearchCV` over `n_estimators`, `max_depth`, `learning_rate`
- Evaluation metrics: MAE, RMSE, MAPE

**Clustering component**
- Normalization via `StandardScaler` / `normalize` on demand and weather features
- Algorithm: `KMeans`, with cluster quality assessed via Silhouette, Calinski-Harabasz, and Davies-Bouldin scores
- Dimensionality reduction via PCA for 2D visualization

## Tech Stack

- **Backend:** Flask
- **Frontend:** HTML, Bootstrap
- **Data handling:** Pandas, NumPy
- **Machine learning:** Scikit-learn, XGBoost
- **Visualization:** Matplotlib, Seaborn (rendered to the page as base64-encoded images)

## Installation

```bash
git clone https://github.com/AlizaSaadi/ML_ElectricityDemand_Predictor.git
cd ML_ElectricityDemand_Predictor/frontend
pip install flask pandas numpy scikit-learn xgboost matplotlib seaborn joblib
```

Place the processed dataset at `frontend/data/processed (1).csv` (expected by `app.py`).

## Usage

```bash
cd frontend
python app.py
```

The app starts a local Flask server (default `http://127.0.0.1:5000`). On load, it trains an XGBoost model on the available history, then lets you filter by city, date range, and cluster count to regenerate forecasts and cluster plots.

## Project Structure

```
ML_ElectricityDemand_Predictor/
├── backend-notebook.ipynb        # Exploration / model development notebook
├── frontend/
│   ├── app.py                    # Flask app: training, inference, clustering, routes
│   ├── best_xgb_model.joblib     # Serialized trained XGBoost pipeline
│   ├── final_backend (1).ipynb   # Backend development notebook
│   └── templates/
│       └── index.html            # Dashboard UI
└── LICENSE
```

## Dashboard Visualizations

- Actual vs. predicted demand (XGBoost vs. naive baseline)
- Feature importance from the trained XGBoost model
- Clustering results via PCA 2D projection, colored by cluster and by city
- Cluster quality metrics and cluster size breakdown
- Interactive filters for city, date range, and number of clusters

## License

Released under the [MIT License](LICENSE).
