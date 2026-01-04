# Battery Arbitrage Project

## Overview

This project focuses on analyzing and predicting Locational Marginal Pricing (LMP) in the CAISO (California ISO) energy market. The goal is to leverage these predictions for battery arbitrage strategies—optimizing the charging and discharging of batteries to maximize revenue by buying electricity when prices are low and selling when they are high.

The project utilizes machine learning techniques, specifically XGBoost, to forecast energy prices based on historical price data and renewable energy generation (specifically Solar). Beyond price prediction, this project explores how renewable generation and temporal market dynamics influence short-term electricity price behavior.

## Problem Statement

Electricity prices in wholesale markets exhibit strong temporal patterns and volatility driven by demand fluctuations and variable renewable generation. Understanding and modeling these dynamics is essential for evaluating energy storage operation strategies and assessing system-level behavior. This project investigates whether short-term electricity prices can be reasonably forecasted using historical price signals and solar generation data.

## Motivation

Energy storage plays a critical role in integrating variable renewable energy into power systems. Understanding short-term price formation and arbitrage opportunities provides insight into how storage can support grid flexibility, reduce curtailment, and improve economic efficiency in renewable-heavy systems. This project serves as an exploratory step toward modeling data-driven decision-making for storage operation in real-world electricity markets.

## Features

-   **Data Acquisition**: Automated fetching of real-time market data (LMP) and fuel mix data from CAISO using the `gridstatus` library.
-   **Data Processing**: Cleaning, merging, and resampling of high-frequency data into hourly intervals for analysis.
-   **Feature Engineering**: Creation of temporal features (hour of day, day of week) and lag features (previous hour price, 24-hour lag price) to capture market dynamics.
-   **Price Prediction**: Implementation of an XGBoost regressor to predict future electricity prices.
-   **Visualization**: Interactive plots using Plotly to visualize actual vs. predicted prices and solar generation profiles.

## Project Structure

```
battery_abirtrage_project/
├── notebooks/                  # Jupyter notebooks for analysis and modeling
│   ├── 01_data_cleaning.ipynb   # Initial data fetching and exploration (July 2023)
│   ├── 02_december_2024_testing.ipynb # Modeling and testing on December 2024 data
│   ├── 03_july_2024_testing.ipynb     # Testing and analysis for July 2024
│   └── july_grid_model.json     # Model configuration / results
├── src/                         # Source code (for future modularization)
├── requirements.txt             # Python dependencies
└── README.md                    # Project documentation
```

## Installation

To run this project, you need Python installed along with the following libraries. It is recommended to use a virtual environment.

1.  Clone the repository:
    ```bash
    git clone <repository-url>
    cd battery_abirtrage_project
    ```

2.  Install the required dependencies:
    ```bash
    pip install pandas gridstatus xgboost scikit-learn plotly strenum
    ```
    *Note: `strenum` is currently used to patch `gridstatus` for compatibility in some environments.*

## Usage

The project is currently structured around Jupyter Notebooks. To get started:

1.  Launch Jupyter Notebook or Lab:
    ```bash
    jupyter notebook
    ```

2.  Navigate to the `notebooks/` directory.

3.  Open and run the notebooks:
    -   Start with `01_data_cleaning.ipynb` to understand the data fetching and cleaning process.
    -   Explore `02_december_2024_testing.ipynb` to see the XGBoost model implementation and performance evaluation on recent data.

## Methodology

1.  **Data Ingestion**: We query the CAISO OASIS API via `gridstatus` to get `REAL_TIME_5_MIN` market prices and fuel mix data.
2.  **Preprocessing**: Timestamps are converted to UTC, and data is resampled to hourly averages.
3.  **Modeling**: An XGBoost regressor was used as a baseline predictive model to evaluate how much short-term price dynamics can be explained by historical prices, temporal structure, and solar generation alone. Key features include:
    -   `hour`: Hour of the day (0-23)
    -   `day_of_week`: Day of the week (0-6)
    -   `price_lag_1h`: Price from the previous hour
    -   `price_lag_24h`: Price from the same hour the previous day
    -   `Solar`: Solar generation output
4.  **Evaluation**: The model is evaluated using Mean Absolute Error (MAE) to quantify prediction accuracy.

## Results

- The model captures strong intraday price structure and short-term price autocorrelation.

- Prediction accuracy degrades during extreme price events, indicating the absence of system-level and operational drivers.

- Solar generation influences prices indirectly through market dynamics rather than as a dominant standalone predictor
## Limitations

-   The model relies on historical price and solar generation data and does not incorporate physical grid constraints or real-time system conditions.
-   Weather variables and demand forecasts are not explicitly modeled.
-   The use of lagged price features may partially capture autocorrelation rather than underlying causal drivers.
-   Battery operational constraints (efficiency, degradation, power limits) are not yet implemented in the arbitrage logic.

## Future Work

-   Modularize code from notebooks into the `src/` directory for better maintainability.
-   Incorporate additional features such as weather data, wind generation, and demand forecasts.
-   Implement a backtesting engine to simulate battery storage operations and calculate potential revenue.
-   Deploy the model for real-time inference.
