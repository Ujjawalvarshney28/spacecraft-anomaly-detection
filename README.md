# Spacecraft Anomaly Detection on NASA’s P-1 Telemetry

I wanted to see whether an LSTM could catch unusual spacecraft sensor readings more reliably than a simple statistical rule. I tested both approaches on NASA’s P-1 telemetry channel, where experts had marked three anomaly events.

## How I built it

I started with a 3-sigma baseline. It raises an alert whenever a sensor reading falls more than three standard deviations from the training average.

For the LSTM, I used the previous 250 time steps of sensor readings and spacecraft commands to predict the next reading. I smoothed the prediction errors and set the alert threshold using the 99th percentile of errors on the validation data.

I tested both methods on the same time period. Consecutive flagged readings counted as one alert. I counted an expert-marked event as detected if an alert overlapped it.

## What I found

| Detector | Total alerts | False alarms | Events caught | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| 3-sigma baseline | 36 | 33 | 2 of 3 | 8.3% | 66.7% |
| LSTM | 11 | 10 | 1 of 3 | 9.1% | 33.3% |

The LSTM gave me fewer alerts to investigate. False alarms dropped from 33 to 10, but it also caught one fewer event than the baseline. If my priority on P-1 were to catch as many labeled events as possible, I’d choose the baseline. With only three events in this test, I’d want to see results from more channels before making that choice for another sensor.

[View the results CSV](./P-1_baseline_vs_lstm.csv)

## Run the project

1. Install Jupyter, NumPy, pandas, Matplotlib and PyTorch.
2. Keep `train P-1.npy`, `test P-1.npy` and `labeled_anomalies.csv` in the same folder as the notebook.
3. Open the notebook in Jupyter and run the cells from top to bottom. It plots the sensor readings, trains the LSTM and compares both detectors against the expert labels.

## Dataset

I used the P-1 channel from the [NASA SMAP–MSL telemetry dataset](https://www.kaggle.com/datasets/patrickfleith/nasa-anomaly-detection-dataset-smap-msl).
