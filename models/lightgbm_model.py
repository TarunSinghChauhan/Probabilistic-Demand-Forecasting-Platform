import lightgbm as lgb
import optuna
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error

class LightGBMForecaster:
    def __init__(self, target='units_sold_imputed'):
        self.target = target
        self.model = None
        self.best_params = None

    def wape_metric(self, y_true, y_pred):
        return np.sum(np.abs(y_true - y_pred)) / np.sum(y_true)

    def train_with_tuning(self, train_df, val_df, features, n_trials=100):
        def objective(trial):
            param = {
                'objective': 'regression',
                'metric': 'rmse',
                'verbosity': -1,
                'boosting_type': 'gbdt',
                'num_leaves': trial.suggest_int('num_leaves', 50, 500),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2),
                'feature_fraction': trial.suggest_float('feature_fraction', 0.5, 1.0),
                'min_child_samples': trial.suggest_int('min_child_samples', 20, 200),
            }
            
            # Simple 1-fold time-series split as val_df is already the future of train_df
            dtrain = lgb.Dataset(train_df[features], label=train_df[self.target])
            dval = lgb.Dataset(val_df[features], label=val_df[self.target], reference=dtrain)
            
            gbm = lgb.train(param, dtrain, valid_sets=[dval], 
                            callbacks=[lgb.early_stopping(stopping_rounds=10)])
            
            preds = gbm.predict(val_df[features])
            return self.wape_metric(val_df[self.target], preds)

        study = optuna.create_study(direction='minimize')
        study.optimize(objective, n_trials=n_trials)
        self.best_params = study.best_params
        
        # Final training
        dtrain = lgb.Dataset(train_df[features], label=train_df[self.target])
        self.model = lgb.train(self.best_params, dtrain)
        return self

    def predict(self, df, features):
        return self.model.predict(df[features])
