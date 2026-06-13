import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

class QuantileRegressionManager:
    def __init__(self, quantiles=[0.1, 0.5, 0.9]):
        self.quantiles = quantiles
        self.models = {}

    def train(self, X_train, y_train, features):
        for q in self.quantiles:
            print(f"Training LightGBM for quantile {q}...")
            model = lgb.LGBMRegressor(
                objective='quantile',
                alpha=q,
                num_leaves=64,
                learning_rate=0.05,
                n_estimators=500
            )
            model.fit(X_train[features], y_train)
            self.models[q] = model
            
    def predict(self, X_test, features):
        preds = {q: self.models[q].predict(X_test[features]) for q in self.quantiles}
        preds_df = pd.DataFrame(preds)
        
        # Isotonic regression to fix quantile crossing
        # For each row, ensure q0.1 <= q0.5 <= q0.9
        corrected_preds = []
        for i in range(len(preds_df)):
            row = preds_df.iloc[i].values
            ir = IsotonicRegression(out_of_bounds='clip')
            corrected_preds.append(ir.fit_transform(self.quantiles, row))
            
        return pd.DataFrame(corrected_preds, columns=[f'q_{q}' for q in self.quantiles])
