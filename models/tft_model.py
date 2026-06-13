import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor
from pytorch_forecasting import TimeSeriesDataSet, TemporalFusionTransformer, QuantileLoss
from pytorch_forecasting.metrics import MAE, SMAPE
import mlflow.pytorch
import pandas as pd
import numpy as np
import os

class TFTForecaster:
    def __init__(self, max_epochs=50, batch_size=128):
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.model = None
        self.trainer = None

    def prepare_data(self, df):
        # TFT requires a time_idx (integer sequence)
        df['time_idx'] = (df['sale_date'] - df['sale_date'].min()).dt.days
        
        # Categorical features must be strings
        df['product_id'] = df['product_id'].astype(str)
        df['store_id'] = df['store_id'].astype(str)
        df['category'] = df['category'].astype(str)
        
        return df

    def create_dataset(self, df, max_encoder_length=56, max_prediction_length=28):
        dataset = TimeSeriesDataSet(
            df,
            time_idx="time_idx",
            target="units_sold_imputed",
            group_ids=["product_id", "store_id"],
            min_encoder_length=max_encoder_length // 2,
            max_encoder_length=max_encoder_length,
            min_prediction_length=1,
            max_prediction_length=max_prediction_length,
            static_categoricals=["product_id", "store_id", "category"],
            static_reals=["cost_price"],
            time_varying_known_categoricals=["promotion_flag", "is_holiday", "is_weekend"],
            time_varying_known_reals=["time_idx", "price_on_date", "temperature_celsius"],
            time_varying_unknown_reals=["units_sold_imputed", "rolling_mean_7", "rolling_std_7"],
            target_normalizer=None, # Usually recommended to use GroupNormalizer for demand
            add_relative_time_idx=True,
            add_target_scales=True,
            add_encoder_length=True,
        )
        return dataset

    def train(self, train_ds, val_ds):
        train_dataloader = train_ds.to_dataloader(train=True, batch_size=self.batch_size, num_workers=0)
        val_dataloader = val_ds.to_dataloader(train=False, batch_size=self.batch_size * 10, num_workers=0)

        early_stop_callback = EarlyStopping(monitor="val_loss", min_delta=1e-4, patience=5, verbose=False, mode="min")
        lr_logger = LearningRateMonitor()
        
        self.trainer = pl.Trainer(
            max_epochs=self.max_epochs,
            accelerator="auto",
            enable_model_summary=True,
            gradient_clip_val=0.1,
            callbacks=[lr_logger, early_stop_callback],
        )

        self.model = TemporalFusionTransformer.from_dataset(
            train_ds,
            learning_rate=0.03,
            hidden_size=16,
            attention_head_size=1,
            dropout=0.1,
            hidden_continuous_size=8,
            loss=QuantileLoss(),
            log_interval=10,
            reduce_on_plateau_patience=4,
        )

        print(f"Number of parameters in network: {self.model.size()/1e3:.1f}k")
        
        mlflow.pytorch.autolog()
        with mlflow.start_run():
            self.trainer.fit(
                self.model,
                train_dataloaders=train_dataloader,
                val_dataloaders=val_dataloader,
            )
        
        return self

    def predict(self, dataloader):
        return self.model.predict(dataloader, return_index=True, show_progress_bar=True)
