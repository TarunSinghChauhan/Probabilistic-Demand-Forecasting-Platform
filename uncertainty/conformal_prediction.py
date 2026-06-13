import numpy as np
import pandas as pd

class ConformalPredictor:
    def __init__(self, alpha=0.2): # 1 - alpha = 0.8 coverage
        self.alpha = alpha
        self.conformity_scores = {}

    def calibrate(self, cal_df, y_true, y_pred, categories):
        # Mondrian: separate scores per category
        scores = np.abs(y_true - y_pred)
        unique_cats = categories.unique()
        
        for cat in unique_cats:
            cat_mask = (categories == cat)
            cat_scores = scores[cat_mask]
            if len(cat_scores) > 0:
                # q-hat = (1-alpha) quantile of absolute residuals
                q_hat = np.quantile(cat_scores, 1 - self.alpha, method='higher')
                self.conformity_scores[cat] = q_hat
            else:
                self.conformity_scores[cat] = np.quantile(scores, 1 - self.alpha)

    def predict(self, y_pred, categories):
        lower = []
        upper = []
        for p, cat in zip(y_pred, categories):
            q_hat = self.conformity_scores.get(cat, np.mean(list(self.conformity_scores.values())))
            lower.append(max(0, p - q_hat))
            upper.append(p + q_hat)
        return np.array(lower), np.array(upper)
