import numpy as np
import scipy.stats as stats

class InventoryOptimizer:
    def __init__(self, service_level=0.95):
        self.service_level = service_level
        self.z_score = stats.norm.ppf(service_level)

    def calculate_safety_stock(self, forecast_std, lead_time):
        # Safety Stock = Z * std_demand * sqrt(lead_time)
        return self.z_score * forecast_std * np.sqrt(lead_time)

    def calculate_reorder_point(self, mean_demand, safety_stock, lead_time):
        # ROP = (Mean Demand * Lead Time) + Safety Stock
        return (mean_demand * lead_time) + safety_stock

    def calculate_eoq(self, annual_demand, order_cost=50, holding_cost_rate=0.2, unit_cost=10):
        # EOQ = sqrt(2 * D * S / H)
        # H = holding_cost_rate * unit_cost
        h = holding_cost_rate * unit_cost
        if h == 0: return 0
        return np.sqrt((2 * annual_demand * order_cost) / h)

    def recommend(self, product_id, current_stock, forecast_mean, forecast_q90, lead_time):
        # Use difference between 90th percentile and mean as uncertainty proxy
        uncertainty = forecast_q90 - forecast_mean
        safety_stock = self.calculate_safety_stock(uncertainty, lead_time)
        rop = self.calculate_reorder_point(forecast_mean, safety_stock, lead_time)
        
        action = "HOLD"
        if current_stock <= rop:
            action = "REORDER"
        
        return {
            "safety_stock": round(safety_stock, 2),
            "reorder_point": round(rop, 2),
            "recommended_action": action,
            "stockout_risk": "HIGH" if current_stock < (forecast_mean * lead_time) else "LOW"
        }
