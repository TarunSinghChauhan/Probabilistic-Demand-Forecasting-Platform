from prophet import Prophet
import pandas as pd
import numpy as np
from joblib import Parallel, delayed

class ProphetForecaster:
    def __init__(self, n_jobs=-1):
        self.n_jobs = n_jobs

    def fit_predict_sku(self, train_group, test_group):
        # Prophet expects 'ds' and 'y' columns
        df_prophet = train_group[['sale_date', 'units_sold_imputed']].rename(
            columns={'sale_date': 'ds', 'units_sold_imputed': 'y'}
        )
        
        m = Prophet(weekly_seasonality=True, yearly_seasonality=True)
        m.add_country_holidays(country_name='US')
        
        # Add promotion as regressor if present
        if 'promotion_flag' in train_group.columns:
            df_prophet['promotion_flag'] = train_group['promotion_flag']
            m.add_regressor('promotion_flag')
            
        try:
            m.fit(df_prophet)
            
            # Create future dataframe for the test period
            future = test_group[['sale_date', 'promotion_flag']].rename(columns={'sale_date': 'ds'})
            forecast = m.predict(future)
            return (train_group.name, forecast['yhat'].values)
        except Exception as e:
            # Fallback
            return (train_group.name, np.tile(df_prophet['y'].mean(), len(test_group)))

    def run_parallel(self, train_df, test_df):
        train_groups = train_df.groupby(['product_id', 'store_id'])
        test_groups = test_df.groupby(['product_id', 'store_id'])
        
        sku_pairs = list(train_groups.groups.keys())
        
        results = Parallel(n_jobs=self.n_jobs)(
            delayed(self.fit_predict_sku)(train_groups.get_group(k), test_groups.get_group(k)) 
            for k in sku_pairs if k in test_groups.groups
        )
        return dict(results)
