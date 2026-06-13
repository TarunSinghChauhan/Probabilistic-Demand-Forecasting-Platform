from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
import numpy as np

class ColdStartForecaster:
    def __init__(self, n_clusters=20):
        self.n_clusters = n_clusters
        self.cluster_model = KMeans(n_clusters=n_clusters, random_state=42)
        self.scaler = StandardScaler()
        self.cluster_priors = {} # Maps cluster_id to average daily sales pattern

    def fit_clusters(self, products_df, sales_df):
        print("Clustering products based on static features...")
        # Features: cost_price, category (encoded), is_perishable
        features = ['cost_price', 'is_perishable']
        X = products_df[features].copy()
        X_scaled = self.scaler.fit_transform(X)
        
        products_df['cluster_id'] = self.cluster_model.fit_predict(X_scaled)
        
        # Calculate average demand pattern (e.g., weekly) for each cluster
        sales_with_cat = sales_df.merge(products_df[['product_id', 'cluster_id']], on='product_id')
        sales_with_cat['sale_date'] = pd.to_datetime(sales_with_cat['sale_date'])
        sales_with_cat['day_of_week'] = sales_with_cat['sale_date'].dt.dayofweek
        
        # Normalized weekly pattern
        priors = sales_with_cat.groupby(['cluster_id', 'day_of_week'])['units_sold'].mean().unstack()
        self.cluster_priors = priors.div(priors.sum(axis=1), axis=0).to_dict('index')
        self.products_df = products_df
        return self

    def get_sku_prior(self, new_sku_features):
        # find nearest cluster
        feat_scaled = self.scaler.transform(new_sku_features.reshape(1, -1))
        cluster_id = self.cluster_model.predict(feat_scaled)[0]
        return self.cluster_priors[cluster_id]

    def predict(self, product_id, history_days, horizon=28):
        # Bayesian blend: Weight of prior decreases as history increases
        # Weight = max(0, (90 - days_of_history) / 90)
        weight_prior = max(0, (90 - history_days) / 90)
        
        # Simplified: return the blend of cluster pattern and recent observed mean
        # In a real system, you'd use the cluster trend + SKU-specific bias
        return weight_prior # This would be used in the ensemble logic
