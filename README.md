# Wind Speed Prediction using LSTM

## Project Overview

This project focuses on **multivariate time-series forecasting** using Long Short-Term Memory (LSTM) networks. It uses historical weather observations to predict future weather conditions, with particular focus on wind speed prediction.

Two Encoder–Decoder LSTM architectures are implemented and compared:
- **E1D1:** One Encoder LSTM and one Decoder LSTM.
- **E2D2:** Two Encoder LSTM layers and two Decoder LSTM layers.

## Dataset

- **Dataset:** [Wind Speed Prediction Dataset – Kaggle](https://www.kaggle.com/datasets/fedesoriano/wind-speed-prediction-dataset)
- **Time Period:** 1961–1978
- **Total Records:** 6,574 daily observations
- **Features:** 8

### Dataset Features

| Feature | Description |
|---|---|
| WIND | Wind speed |
| IND | Wind indicator |
| RAIN | Rainfall |
| IND.1 | Rain indicator |
| T.MAX | Maximum temperature |
| IND.2 | Temperature indicator |
| T.MIN | Minimum temperature |
| T.MIN.G | Minimum grass temperature |

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- TensorFlow / Keras

## Project Workflow

1. **Data Collection:** Loaded the historical weather dataset from Kaggle.
2. **Data Preprocessing:** Converted DATE into datetime format, handled missing values, and performed exploratory data analysis.
3. **Feature Scaling:** Applied MinMaxScaler with a feature range of (-1, 1).
4. **Sequence Generation:** Used a sliding-window approach to create input and output sequences.
5. **Model Development:** Built two Encoder–Decoder LSTM architectures.
6. **Model Training:** Trained both models using Adam optimizer and Huber loss.
7. **Evaluation:** Compared forecasting performance using Mean Absolute Error (MAE).

## Time-Series Forecasting Configuration

| Parameter | Value |
|---|---|
| Input Sequence | Previous 10 days |
| Forecast Horizon | Next 5 days |
| Number of Features | 8 |
| Training Epochs | 25 |
| Batch Size | 32 |
| Optimizer | Adam |
| Loss Function | Huber Loss |
| Learning Rate | 0.001 |
| Learning Rate Scheduler | 10% reduction per epoch |

The models use the previous 10 days of multivariate weather observations to forecast the next 5 days.

## Model Architectures

### 1. E1D1 – Single Encoder-Decoder LSTM

- One Encoder LSTM layer with 100 units.
- One Decoder LSTM layer with 100 units.
- TimeDistributed Dense output layer.

**Total Parameters:** 124,808

### 2. E2D2 – Stacked Encoder-Decoder LSTM

- Two Encoder LSTM layers with 100 units each.
- Two Decoder LSTM layers with 100 units each.
- TimeDistributed Dense output layer.

**Total Parameters:** 285,608

## Model Evaluation

Both models were evaluated using Mean Absolute Error (MAE) after inverse-transforming the predictions to their original scale.

### Wind Speed Prediction Results

| Forecast Day | E1D1 MAE | E2D2 MAE |
|---|---:|---:|
| Day 1 | 3.0466 | 3.0777 |
| Day 2 | 3.4902 | 3.5075 |
| Day 3 | 3.6049 | 3.6312 |
| Day 4 | 3.6429 | 3.6739 |
| Day 5 | 3.6805 | 3.7207 |

**Observation:** E1D1 achieved lower MAE than E2D2 across all five forecast days for the WIND feature in this experiment.

## Visualization

The project includes:
- Historical wind speed visualization.
- Feature distribution and correlation analysis.
- Training and validation loss curves.
- Actual vs. predicted forecasting comparisons.

## Key Learnings

- Understanding multivariate time-series forecasting.
- Working with sliding-window sequence generation.
- Building Encoder–Decoder LSTM architectures.
- Applying feature scaling and inverse transformation.
- Comparing deep learning models using MAE.

## Author

**Ashif Ali**

GitHub: [@always-ashif](https://github.com/always-ashif)
