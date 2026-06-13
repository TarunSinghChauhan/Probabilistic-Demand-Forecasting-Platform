import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error

class NaiveForecaster:
    def predict(self, test_df):
        # Naive: predict last week's value for same day of week
        # Assumes test_df has 'units_sold_lag_7'
        return test_df['units_sold_lag_7'].fillna(0)

def calculate_metrics(y_true, y_pred):
    wape = np.sum(np.abs(y_true - y_pred)) / np.sum(y_true)
    bias = np.mean(y_pred - y_true)
    mae = mean_absolute_error(y_true, y_pred)
    return {"WAPE": wape, "Bias": bias, "MAE": mae}
