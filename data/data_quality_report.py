import pandas as pd
import numpy as np
import os

BASE_DIR = r"C:\Users\Tarun\.gemini\antigravity\scratch\demand_forecasting_platform\data"

def run_report():
    print("--- Loading Data for Quality Report ---")
    products = pd.read_csv(os.path.join(BASE_DIR, "products.csv"))
    stores = pd.read_csv(os.path.join(BASE_DIR, "stores.csv"))
    sales = pd.read_csv(os.path.join(BASE_DIR, "daily_sales.csv"))
    signals = pd.read_csv(os.path.join(BASE_DIR, "external_signals.csv"))
    promos = pd.read_csv(os.path.join(BASE_DIR, "promotions.csv"))
    
    report = {}
    
    # 1. Missing Value Rates
    report['missing_values'] = {
        "products": products.isnull().mean().to_dict(),
        "stores": stores.isnull().mean().to_dict(),
        "sales": sales.isnull().mean().to_dict(),
        "signals": signals.isnull().mean().to_dict()
    }
    
    # 2. Stockout Frequency by Category
    sales_prod = sales.merge(products[['product_id', 'category']], on='product_id')
    stockout_rates = sales_prod.groupby('category')['stock_available_flag'].apply(lambda x: (x == 0).mean())
    report['stockout_rates'] = stockout_rates.to_dict()
    
    # 3. Demand Volatility by SKU (Coefficient of Variation)
    def calculate_cv(group):
        if group['units_sold'].mean() == 0: return 0
        return group['units_sold'].std() / group['units_sold'].mean()
    
    volatility = sales.groupby('product_id').apply(calculate_cv)
    report['volatility_stats'] = {
        "mean_cv": volatility.mean(),
        "max_cv": volatility.max(),
        "min_cv": volatility.min()
    }
    
    # 4. Cold-Start SKU Count
    # Defined as SKUs launched in the last 3 months
    launch_dates = pd.to_datetime(products['launch_date'])
    ref_date = pd.to_datetime("2024-12-31")
    cold_start_count = (launch_dates > (ref_date - pd.Timedelta(days=90))).sum()
    report['cold_start_sku_count'] = int(cold_start_count)
    
    # 5. Seasonality Strength (ACF at lag 7 for weekly)
    def seasonality_score(group):
        if len(group) < 14: return 0
        return group['units_sold'].autocorr(lag=7)
    
    # Sample a few products to check seasonality strength
    sample_skus = sales['product_id'].unique()[:50]
    seasonality = sales[sales['product_id'].isin(sample_skus)].groupby('product_id').apply(seasonality_score)
    report['mean_weekly_seasonality_score'] = seasonality.mean()
    
    # Print results
    print("\n--- DATA QUALITY REPORT ---")
    print(f"Total Sales Records: {len(sales)}")
    print(f"Cold-Start SKUs: {report['cold_start_sku_count']}")
    print(f"Global Missing Values: {sum([sum(v.values()) for v in report['missing_values'].values()])}")
    print("\nStockout Frequency by Category:")
    for cat, rate in report['stockout_rates'].items():
        print(f"  {cat}: {rate:.2%}")
    
    print(f"\nDemand Volatility (Mean CV): {report['volatility_stats']['mean_cv']:.4f}")
    print(f"Seasonality Strength (Avg ACF lag 7): {report['mean_weekly_seasonality_score']:.4f}")
    print("\n--------------------------")

if __name__ == "__main__":
    run_report()
