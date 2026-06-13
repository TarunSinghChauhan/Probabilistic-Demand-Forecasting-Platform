import pandas as pd
import numpy as np
from faker import Faker
import random
from datetime import datetime, timedelta
import os

# Initialize Faker and seed for reproducibility
fake = Faker()
Faker.seed(42)
np.random.seed(42)

BASE_DIR = r"C:\Users\Tarun\.gemini\antigravity\scratch\demand_forecasting_platform\data"

def generate_products(n=2000):
    categories = {
        "Beverages": ["Soft Drinks", "Juices", "Water", "Energy Drinks"],
        "Dairy": ["Milk", "Cheese", "Yogurt", "Butter"],
        "Produce": ["Fruits", "Vegetables"],
        "Meat & Seafood": ["Chicken", "Beef", "Fish"],
        "Pantry": ["Grains", "Canned Goods", "Spices", "Oil"],
        "Frozen Foods": ["Ice Cream", "Frozen Pizza", "Vegetables"],
        "Snacks": ["Chips", "Cookies", "Nuts"],
        "Toys": ["Action Figures", "Dolls", "Board Games"]
    }
    
    product_data = []
    cat_keys = list(categories.keys())
    
    for i in range(n):
        category = random.choice(cat_keys)
        subcategory = random.choice(categories[category])
        
        # Power law for prices: most products are cheap, some expensive
        cost_price = np.random.pareto(3) * 20 + 2
        selling_price = cost_price * (1 + np.random.uniform(0.15, 0.5))
        
        is_cold_start = i >= (n - 200) # Last 200 are cold start
        launch_date = datetime(2024, 9, 1) + timedelta(days=random.randint(0, 90)) if is_cold_start \
                      else datetime(2022, 1, 1) - timedelta(days=random.randint(0, 730))
        
        product_data.append({
            "product_id": f"PROD_{i:04d}",
            "name": fake.word().capitalize() + " " + subcategory,
            "category": category,
            "subcategory": subcategory,
            "brand": fake.company(),
            "cost_price": round(cost_price, 2),
            "selling_price": round(selling_price, 2),
            "stock_quantity": random.randint(50, 1000),
            "supplier_id": f"SUP_{random.randint(1, 20):02d}",
            "lead_time_days": random.randint(1, 14),
            "min_reorder_quantity": random.randint(10, 100),
            "shelf_life_days": random.randint(3, 365) if category != "Produce" else random.randint(3, 10),
            "is_perishable": category in ["Dairy", "Produce", "Meat & Seafood"],
            "launch_date": launch_date.strftime("%Y-%m-%d"),
            "is_active": True
        })
    
    df = pd.DataFrame(product_data)
    df.to_csv(os.path.join(BASE_DIR, "products.csv"), index=False)
    return df

def generate_stores(n=50):
    regions = ["North", "South", "East", "West", "Central"]
    store_types = ["Hypermarket", "Supermarket", "Convenience"]
    cities = [fake.city() for _ in range(20)]
    
    store_data = []
    for i in range(n):
        store_data.append({
            "store_id": f"STORE_{i:02d}",
            "store_name": f"{fake.company()} {random.choice(store_types)}",
            "city": random.choice(cities),
            "state": fake.state(),
            "region": random.choice(regions),
            "store_type": random.choice(store_types),
            "store_size_sqft": random.randint(2000, 50000),
            "opening_date": (datetime(2020, 1, 1) + timedelta(days=random.randint(0, 365))).strftime("%Y-%m-%d"),
            "num_staff": random.randint(5, 100)
        })
    df = pd.DataFrame(store_data)
    df.to_csv(os.path.join(BASE_DIR, "stores.csv"), index=False)
    return df

def generate_external_signals(start_date, end_date, cities):
    dates = pd.date_range(start_date, end_date)
    signals = []
    
    holidays = {
        (12, 25): "Christmas",
        (1, 1): "New Year",
        (7, 4): "Independence Day",
        (11, 25): "Thanksgiving" # Simplified
    }
    
    for city in cities:
        # Base CCI for the city
        base_cci = np.random.uniform(95, 105)
        
        for date in dates:
            month = date.month
            day_of_week = date.dayofweek
            
            # Realistic temperature (seasonal)
            temp = 15 + 15 * np.sin(2 * np.pi * (date.dayofyear - 100) / 365) + np.random.normal(0, 3)
            rainfall = max(0, np.random.normal(2, 5)) if random.random() < 0.2 else 0
            
            holiday_name = holidays.get((date.month, date.day), None)
            
            signals.append({
                "date": date.strftime("%Y-%m-%d"),
                "city": city,
                "temperature_celsius": round(temp, 1),
                "rainfall_mm": round(rainfall, 1),
                "is_holiday": holiday_name is not None,
                "holiday_name": holiday_name,
                "is_weekend": day_of_week >= 5,
                "school_term_flag": 1 if month not in [6, 7, 8, 12] else 0,
                "local_event_flag": 1 if random.random() < 0.05 else 0,
                "local_event_name": fake.catch_phrase() if random.random() < 0.05 else None,
                "consumer_confidence_index": round(base_cci + np.random.normal(0, 1), 2)
            })
            
    df = pd.DataFrame(signals)
    df.to_csv(os.path.join(BASE_DIR, "external_signals.csv"), index=False)
    return df

def generate_promotions(products, stores, start_date, end_date):
    promo_types = ["Discount", "BOGO", "Bundle"]
    promotions = []
    
    # Generate ~5000 unique promotion records
    for _ in range(5000):
        prod = random.choice(products['product_id'].values)
        store = random.choice(stores['store_id'].values)
        
        s_date = start_date + timedelta(days=random.randint(0, (end_date - start_date).days - 14))
        duration = random.randint(3, 14)
        e_date = s_date + timedelta(days=duration)
        
        p_type = random.choice(promo_types)
        lift = {"Discount": 0.3, "BOGO": 0.6, "Bundle": 0.25}[p_type] + random.uniform(0, 0.1)
        
        promotions.append({
            "promotion_id": f"PROM_{len(promotions):05d}",
            "product_id": prod,
            "store_id": store,
            "start_date": s_date.strftime("%Y-%m-%d"),
            "end_date": e_date.strftime("%Y-%m-%d"),
            "promotion_type": p_type,
            "discount_percentage": random.randint(5, 50) if p_type == "Discount" else 0,
            "expected_lift_percentage": round(lift * 100, 2)
        })
        
    df = pd.DataFrame(promotions)
    df.to_csv(os.path.join(BASE_DIR, "promotions.csv"), index=False)
    return df

def generate_sales(products, stores, external_signals, promotions):
    # To keep this manageable, we'll simulate a subset of product-store pairs
    # Top 20% products generate 80% revenue
    prod_ids = products['product_id'].tolist()
    # Weights for power law
    weights = np.random.pareto(2, len(prod_ids))
    weights = weights / weights.sum()
    
    active_pairs = []
    # Pick 500 key product-store combinations to simulate
    for _ in range(500):
        p = np.random.choice(prod_ids, p=weights)
        s = random.choice(stores['store_id'].tolist())
        active_pairs.append((p, s))
    active_pairs = list(set(active_pairs))
    
    start_date = datetime(2022, 1, 1)
    end_date = datetime(2024, 12, 31)
    dates = pd.date_range(start_date, end_date)
    
    sales_records = []
    
    # Pre-index promos for fast lookup
    promotions['start_date'] = pd.to_datetime(promotions['start_date'])
    promotions['end_date'] = pd.to_datetime(promotions['end_date'])
    
    # Pre-process product info
    prod_info = products.set_index('product_id')[['category', 'selling_price', 'launch_date']].to_dict('index')
    store_info = stores.set_index('store_id')[['city']].to_dict('index')
    
    print(f"Generating sales for {len(active_pairs)} pairs...")
    
    for product_id, store_id in active_pairs:
        p_meta = prod_info[product_id]
        launch_date = pd.to_datetime(p_meta['launch_date'])
        category = p_meta['category']
        base_price = p_meta['selling_price']
        city = store_info[store_id]['city']
        
        # Base demand for this pair (scaled by power-law weight)
        base_demand = np.random.uniform(5, 50) 
        
        # Filter signals for this city
        city_signals = external_signals[external_signals['city'] == city].set_index('date').to_dict('index')
        # Filter promos for this pair
        pair_promos = promotions[(promotions['product_id'] == product_id) & (promotions['store_id'] == store_id)]
        
        for date in dates:
            if date < launch_date:
                continue
            
            d_str = date.strftime("%Y-%m-%d")
            sig = city_signals.get(d_str, {})
            
            # 1. Weekly seasonality (Weekend uplift 20-35%)
            weekly_mult = 1.0
            if date.dayofweek >= 5:
                weekly_mult = 1 + np.random.uniform(0.20, 0.35)
                
            # 2. Annual seasonality
            # Christmas peak
            annual_mult = 1.0
            day_of_year = date.dayofyear
            if 350 <= day_of_year <= 360: # Dec 15-25
                annual_mult = 3.0
            elif category == "Beverages" and 150 <= day_of_year <= 240: # Summer
                annual_mult = 1.5
            elif category == "Toys" and 330 <= day_of_year <= 365: # Holiday season
                annual_mult = 2.5
                
            # 3. Promotion multiplier
            promo_mult = 1.0
            is_on_promo = False
            promo_type = 'None'
            current_promo = pair_promos[(pair_promos['start_date'] <= date) & (pair_promos['end_date'] >= date)]
            if not current_promo.empty:
                is_on_promo = True
                row = current_promo.iloc[0]
                promo_type = row['promotion_type']
                promo_mult = 1 + (row['expected_lift_percentage'] / 100)
                
            # 4. Weather multiplier
            weather_mult = 1.0
            temp = sig.get('temperature_celsius', 20)
            if category == "Beverages" and temp > 25:
                weather_mult = 1 + (temp - 25) * 0.05
                
            # 5. Noise
            noise = np.random.normal(1, 0.1)
            
            # Final Demand
            demand = base_demand * weekly_mult * annual_mult * promo_mult * weather_mult * noise
            
            # Stockout simulation (15% rate)
            stock_available = 0 if np.random.random() < 0.15 else 1
            units_sold = round(demand) if stock_available else round(demand * np.random.uniform(0, 0.2))
            
            sales_records.append({
                "sale_id": f"SALE_{len(sales_records):08d}",
                "product_id": product_id,
                "store_id": store_id,
                "sale_date": d_str,
                "units_sold": units_sold,
                "revenue": round(units_sold * base_price, 2),
                "promotion_flag": 1 if is_on_promo else 0,
                "promotion_type": promo_type,
                "price_on_date": base_price,
                "stock_available_flag": stock_available
            })
            
            if len(sales_records) % 100000 == 0:
                print(f"Generated {len(sales_records)} records...")

    df = pd.DataFrame(sales_records)
    df.to_csv(os.path.join(BASE_DIR, "daily_sales.csv"), index=False)
    return df

if __name__ == "__main__":
    print("Generating products...")
    prods = generate_products(2000)
    print("Generating stores...")
    sts = generate_stores(50)
    print("Generating signals...")
    sigs = generate_external_signals(datetime(2022, 1, 1), datetime(2024, 12, 31), sts['city'].unique())
    print("Generating promotions...")
    promos = generate_promotions(prods, sts, datetime(2022, 1, 1), datetime(2024, 12, 31))
    print("Generating sales...")
    sales = generate_sales(prods, sts, sigs, promos)
    print("Done!")
