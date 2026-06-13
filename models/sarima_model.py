import pandas as pd
import numpy as np
from pmdarima import auto_arima
from joblib import Parallel, delayed
import logging

class SARIMAForecaster:
    def __init__(self, n_jobs=-1):
        self.n_jobs = n_jobs
        self.models = {}

    def fit_predict_sku(self, group, horizon=90):
        sku_store = group.name
        y = group['units_sold_imputed']
        
        try:
            model = auto_arima(y, seasonal=True, m=7, suppress_warnings=True, 
                               error_action='ignore', stepwise=True)
            forecast = model.predict(n_periods=horizon)
            return sku_store, forecast
        except Exception as e:
            # Fallback to naive (last 7 days average) if fitting fails
            fallback = np.tile(y.iloc[-7:].mean(), horizon)
            return sku_store, fallback

    def run_parallel(self, train_df, horizon=90):
        groups = train_df.groupby(['product_id', 'store_id'])
        results = Parallel(n_jobs=self.n_jobs)(
            delayed(self.fit_predict_sku)(group, horizon) for name, group in groups
        )
        return dict(results)
