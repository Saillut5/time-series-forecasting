# Time Series Forecasting

Implementations and comparisons of various time series forecasting models, from classical statistical approaches to modern deep learning techniques. This repository serves as a comprehensive resource for understanding and applying time series analysis.

## Features

*   **Classical Models:** ARIMA, SARIMA, Exponential Smoothing.
*   **Machine Learning Models:** Random Forest, Gradient Boosting, SVM for time series.
*   **Deep Learning Models:** LSTMs, GRUs, Temporal Convolutional Networks (TCNs).
*   **Feature Engineering:** Utilities for creating lagged features, rolling statistics, and Fourier transforms.
*   **Evaluation Metrics:** MAE, MSE, RMSE, MAPE for forecast accuracy.
*   **Visualization:** Tools for plotting time series data, forecasts, and residuals.

## Getting Started

### Installation

```bash
git clone https://github.com/Saillut5/time-series-forecasting.git
cd time-series-forecasting
pip install -r requirements.txt
```

### Usage

```python
from ts_forecasting.data import load_data
from ts_forecasting.models import ARIMAModel
from ts_forecasting.evaluate import evaluate_model

# Load time series data
data = load_data("data/monthly_sales.csv")

# Initialize and train ARIMA model
model = ARIMAModel(order=(5,1,0))
model.train(data["value"])

# Make predictions
forecast = model.predict(steps=12)

# Evaluate model
# evaluate_model(data["value"], forecast)
```

## Project Structure

```
time-series-forecasting/
├── ts_forecasting/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── loader.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── arima.py
│   │   └── lstm.py
│   ├── evaluate/
│   │   ├── __init__.py
│   │   └── metrics.py
│   └── utils/
│       ├── __init__.py
│       └── plots.py
├── notebooks/
│   ├── EDA.ipynb
│   └── Model_Comparison.ipynb
├── requirements.txt
├── README.md
└── LICENSE
```

## Contributing

We welcome contributions! Please see our `CONTRIBUTING.md` for more details.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Badges

[![Python Version](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![GitHub Stars](https://img.shields.io/github/stars/Saillut5/time-series-forecasting.svg?style=social&label=Stars)](https://github.com/Saillut5/time-series-forecasting)
# Simulated change on 2023-01-09 16:14:00
# Simulated change on 2023-01-17 16:28:00
# Simulated change on 2023-01-23 17:27:00
# Simulated change on 2023-01-27 18:57:00
# Simulated change on 2023-02-23 13:35:00
# Simulated change on 2023-03-03 11:42:00
# Simulated change on 2023-03-10 16:30:00
# Simulated change on 2023-03-15 09:12:00
# Simulated change on 2023-05-03 11:41:00
# Simulated change on 2023-05-16 16:54:00
# Simulated change on 2023-05-23 17:10:00
# Simulated change on 2023-05-24 11:26:00
# Simulated change on 2023-05-25 13:54:00
# Simulated change on 2023-06-07 10:41:00
# Simulated change on 2023-06-12 16:34:00
# Simulated change on 2023-06-26 14:21:00
# Simulated change on 2023-06-30 09:33:00
# Simulated change on 2023-07-19 13:43:00
# Simulated change on 2023-07-27 14:58:00
# Simulated change on 2023-08-02 11:44:00
# Simulated change on 2023-08-17 17:38:00
# Simulated change on 2023-08-18 14:25:00
# Simulated change on 2023-08-23 17:49:00
# Simulated change on 2023-09-07 16:39:00
# Simulated change on 2023-09-20 12:53:00
# Simulated change on 2023-09-26 17:31:00
# Simulated change on 2023-10-16 17:15:00
# Simulated change on 2023-10-18 15:50:00
# Simulated change on 2023-11-03 18:42:00
# Simulated change on 2023-11-16 16:07:00
# Simulated change on 2023-11-23 13:10:00
# Simulated change on 2023-12-05 18:00:00
# Simulated change on 2023-12-27 10:45:00
# Simulated change on 2024-01-23 17:51:00
# Simulated change on 2024-01-30 14:51:00
# Simulated change on 2024-02-22 18:23:00
# Simulated change on 2024-02-28 17:08:00
# Simulated change on 2024-03-06 18:02:00
# Simulated change on 2024-03-20 11:18:00
# Simulated change on 2024-04-01 18:48:00
# Simulated change on 2024-04-09 15:54:00
