import pandas as pd
import numpy as np
import os
from datetime import datetime
from pandas.tseries.holiday import USFederalHolidayCalendar

class FeatureEngineer:
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.products = pd.read_csv(os.path.join(data_dir, "products.csv"))
        self.stores = pd.read_csv(os.path.join(data_dir, "stores.csv"))
        self.signals = pd.read_csv(os.path.join(data_dir, "external_signals.csv"))
        self.promos = pd.read_csv(os.path.join(data_dir, "promotions.csv"))
        self.sales = pd.read_csv(os.path.join(data_dir, "daily_sales.csv"))
        
    def preprocess_and_impute(self):
        print("Preprocessing and imputing censored demand...")
        # Merge product info to get categories
        df = self.sales.merge(self.products[['product_id', 'category']], on='product_id')
        
        # Calculate category medians for imputation
        cat_medians = df[df['stock_available_flag'] == 1].groupby(['category', 'sale_date'])['units_sold'].transform('median')
        
        # Impute censored demand (where stock_available_flag is 0)
        df.loc[df['stock_available_flag'] == 0, 'units_sold_imputed'] = cat_medians
        df['units_sold_imputed'] = df['units_sold_imputed'].fillna(df['units_sold'])
        
        # Ensure correct date format
        df['sale_date'] = pd.to_datetime(df['sale_date'])
        self.df = df.sort_values(['product_id', 'store_id', 'sale_date'])
        return self

    def add_temporal_features(self):
        print("Adding temporal features...")
        df = self.df
        df['day_of_week'] = df['sale_date'].dt.dayofweek
        df['day_of_month'] = df['sale_date'].dt.day
        df['week_of_year'] = df['sale_date'].dt.isocalendar().week.astype(int)
        df['month'] = df['sale_date'].dt.month
        df['quarter'] = df['sale_date'].dt.quarter
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['is_month_end'] = df['sale_date'].dt.is_month_end.astype(int)
        df['is_quarter_end'] = df['sale_date'].dt.is_quarter_end.astype(int)
        
        # Holiday distances
        def days_to(date, holiday_month, holiday_day):
            year = date.year
            holiday = datetime(year, holiday_month, holiday_day)
            if date > holiday:
                holiday = datetime(year + 1, holiday_month, holiday_day)
            return (holiday - date).days

        df['days_to_christmas'] = df['sale_date'].apply(lambda x: days_to(x, 12, 25))
        # Thanksgiving is roughly Nov 25th for simplicity in calculation here
        df['days_to_thanksgiving'] = df['sale_date'].apply(lambda x: days_to(x, 11, 25))
        
        self.df = df
        return self

    def add_lag_features(self):
        print("Adding lag features...")
        lags = [1, 7, 14, 21, 28, 35, 42]
        for lag in lags:
            self.df[f'units_sold_lag_{lag}'] = self.df.groupby(['product_id', 'store_id'])['units_sold_imputed'].shift(lag)
        return self

    def add_rolling_features(self):
        print("Adding rolling features...")
        group = self.df.groupby(['product_id', 'store_id'])['units_sold_imputed']
        
        # Rolling means and std
        for window in [7, 14, 28, 56]:
            self.df[f'rolling_mean_{window}'] = group.transform(lambda x: x.shift(1).rolling(window=window).mean())
            self.df[f'rolling_std_{window}'] = group.transform(lambda x: x.shift(1).rolling(window=window).std())
            
        # Max/Min
        for window in [7, 28]:
            self.df[f'rolling_max_{window}'] = group.transform(lambda x: x.shift(1).rolling(window=window).max())
            self.df[f'rolling_min_{window}'] = group.transform(lambda x: x.shift(1).rolling(window=window).min())
            
        # Median
        self.df['rolling_median_14'] = group.transform(lambda x: x.shift(1).rolling(window=14).median())
        
        # EWM
        for span in [7, 14, 28]:
            self.df[f'ewm_mean_{span}'] = group.transform(lambda x: x.shift(1).ewm(span=span).mean())
            
        return self

    def add_promotion_features(self):
        print("Adding promotion features...")
        # Merge promotion info
        self.promos['start_date'] = pd.to_datetime(self.promos['start_date'])
        self.promos['end_date'] = pd.to_datetime(self.promos['end_date'])
        
        # This is complex in a single merge, we'll use sales' existing promo flag or re-derive
        # For simplicity, we use the generated flags in daily_sales
        self.df['days_into_promotion'] = self.df.groupby(['product_id', 'store_id', 'promotion_flag']).cumcount()
        self.df.loc[self.df['promotion_flag'] == 0, 'days_into_promotion'] = 0
        
        # Lift history
        lift_hist = self.df[self.df['promotion_flag'] == 1].groupby('product_id')['units_sold_imputed'].mean()
        baseline_hist = self.df[self.df['promotion_flag'] == 0].groupby('product_id')['units_sold_imputed'].mean()
        self.df['product_promo_lift_avg'] = self.df['product_id'].map(lift_hist / baseline_hist)
        
        return self

    def add_external_features(self):
        print("Adding external features...")
        # Need to merge signals by city and date
        signals = self.signals.copy()
        signals['date'] = pd.to_datetime(signals['date'])
        
        # Get city for each store
        store_cities = self.stores[['store_id', 'city']]
        self.df = self.df.merge(store_cities, on='store_id')
        self.df = self.df.merge(signals, left_on=['city', 'sale_date'], right_on=['city', 'date'], how='left')
        return self

    def add_price_features(self):
        print("Adding price features...")
        # Price vs category avg
        cat_avg_price = self.df.groupby(['category', 'sale_date'])['price_on_date'].transform('mean')
        self.df['price_vs_category_ratio'] = self.df['price_on_date'] / cat_avg_price
        
        # Price change vs last week
        self.df['price_lag_7'] = self.df.groupby(['product_id', 'store_id'])['price_on_date'].shift(7)
        self.df['price_change_pct_7d'] = (self.df['price_on_date'] - self.df['price_lag_7']) / self.df['price_lag_7']
        
        return self

    def create_splits(self):
        print("Creating time-series splits...")
        max_date = self.df['sale_date'].max()
        test_start = max_date - pd.Timedelta(days=90)
        val_start = test_start - pd.Timedelta(days=90)
        
        train = self.df[self.df['sale_date'] < val_start]
        val = self.df[(self.df['sale_date'] >= val_start) & (self.df['sale_date'] < test_start)]
        test = self.df[self.df['sale_date'] >= test_start]
        
        print(f"Train: {train.shape}, Val: {val.shape}, Test: {test.shape}")
        return train, val, test

    def run_pipeline(self):
        return (self.preprocess_and_impute()
                .add_temporal_features()
                .add_lag_features()
                .add_rolling_features()
                .add_promotion_features()
                .add_external_features()
                .add_price_features())

if __name__ == "__main__":
    fe = FeatureEngineer(r"C:\Users\Tarun\.gemini\antigravity\scratch\demand_forecasting_platform\data")
    full_df = fe.run_pipeline().df
    train, val, test = fe.create_splits()
    
    # Save processed features for next steps
    full_df.to_parquet(os.path.join(fe.data_dir, "processed_features.parquet"), index=False)
    print("Feature engineering complete!")
