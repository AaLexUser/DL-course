"""
Smoking Status Prediction - Kaggle Competition v2
Improved model with K-Fold CV and better regularization to reduce overfitting
"""

import os
import random
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from sklearn.preprocessing import RobustScaler
from torch.utils.data import DataLoader, Dataset
from torchmetrics import AUROC


@dataclass
class Config:
    data_dir: str = "data/smoking"
    model_dir: str = "models/smoking"
    batch_size: int = 256
    n_folds: int = 5
    seed: int = 42
    lr: float = 5e-4
    weight_decay: float = 5e-2
    num_workers: int = 0
    max_epochs: int = 50
    patience: int = 15
    log_every_n_steps: int = 10
    dropout: float = 0.4


def set_seed(seed: int = 42):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class SmokingDataset(Dataset):
    def __init__(self, X, y=None):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y) if y is not None else None

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        if self.y is not None:
            return self.X[idx], self.y[idx]
        return self.X[idx]


class SmokingClassifierImproved(pl.LightningModule):
    def __init__(
        self,
        input_dim: int,
        hidden_dims: list | None = None,
        lr: float = 5e-4,
        weight_decay: float = 5e-2,
        dropout: float = 0.4,
    ):
        super().__init__()
        self.save_hyperparameters()

        if hidden_dims is None:
            hidden_dims = [512, 256, 128, 64]

        layers: list[nn.Module] = []
        prev_dim = input_dim

        for i, hidden_dim in enumerate(hidden_dims):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            dropout_rate = dropout * (1 + i * 0.1)
            layers.append(nn.Dropout(min(dropout_rate, 0.5)))
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, 1))
        self.network = nn.Sequential(*layers)

        self.train_auroc = AUROC(task="binary")
        self.val_auroc = AUROC(task="binary")

    def forward(self, x):
        return self.network(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x).squeeze()
        loss = F.binary_cross_entropy_with_logits(y_hat, y)

        probs = torch.sigmoid(y_hat)
        self.train_auroc(probs, y.long())

        self.log("train_loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        self.log("train_auroc", self.train_auroc, prog_bar=True, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x).squeeze()
        loss = F.binary_cross_entropy_with_logits(y_hat, y)

        probs = torch.sigmoid(y_hat)
        self.val_auroc(probs, y.long())

        self.log("val_loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        self.log("val_auroc", self.val_auroc, prog_bar=True, on_step=False, on_epoch=True)
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=7)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "monitor": "val_auroc"},
        }

    def predict_step(self, batch, batch_idx):
        if isinstance(batch, tuple):
            x, _ = batch
        else:
            x = batch
        return torch.sigmoid(self(x).squeeze())


def load_and_preprocess_data(cfg: Config):
    train_df = pd.read_csv(f"{cfg.data_dir}/train.csv")
    test_df = pd.read_csv(f"{cfg.data_dir}/test.csv")

    X = train_df.drop(["id", "smoking"], axis=1).values
    y = train_df["smoking"].values
    X_test = test_df.drop(["id"], axis=1).values
    test_ids = test_df["id"].values

    scaler = RobustScaler()
    X = scaler.fit_transform(X)
    X_test = scaler.transform(X_test)

    return X, y, X_test, test_ids, scaler


def train_fold(X_train, y_train, X_val, y_val, cfg: Config, fold: int):
    print(f"\n{'=' * 60}")
    print(f"Training Fold {fold + 1}/{cfg.n_folds}")
    print(f"{'=' * 60}")

    train_dataset = SmokingDataset(X_train, y_train)
    val_dataset = SmokingDataset(X_val, y_val)

    train_loader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers)
    val_loader = DataLoader(val_dataset, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)

    model = SmokingClassifierImproved(
        input_dim=X_train.shape[1],
        hidden_dims=[512, 256, 128, 64],
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        dropout=cfg.dropout,
    )

    checkpoint_callback = ModelCheckpoint(
        dirpath=f"{cfg.model_dir}/fold_{fold}",
        filename="best-{epoch}-{val_auroc:.4f}",
        monitor="val_auroc",
        mode="max",
        save_top_k=1,
    )

    early_stop_callback = EarlyStopping(monitor="val_auroc", patience=cfg.patience, mode="max", verbose=True)

    logger = CSVLogger("logs", name=f"smoking_fold_{fold}")

    trainer = pl.Trainer(
        max_epochs=cfg.max_epochs,
        callbacks=[checkpoint_callback, early_stop_callback],
        logger=logger,
        log_every_n_steps=cfg.log_every_n_steps,
        deterministic=True,
        accelerator="auto",
        enable_progress_bar=True,
    )

    trainer.fit(model, train_loader, val_loader)

    best_model = SmokingClassifierImproved.load_from_checkpoint(
        checkpoint_callback.best_model_path, input_dim=X_train.shape[1], hidden_dims=[512, 256, 128, 64]
    )

    best_score = checkpoint_callback.best_model_score
    return best_model, best_score.item() if best_score is not None else 0.0
