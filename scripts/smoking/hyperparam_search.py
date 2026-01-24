import os

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader

from scripts.smoking.smoking_classifier import (
    Config,
    SmokingClassifierImproved,
    SmokingDataset,
    load_and_preprocess_data,
    set_seed,
)

HP_VARIANTS = [
    # (lr, weight_decay, dropout, batch_size, name)
    (4e-4, 0.045, 0.38, 256, "v2_hp1"),
    (5.5e-4, 0.055, 0.42, 256, "v2_hp2"),
    (4.5e-4, 0.048, 0.40, 256, "v2_hp3"),
    (4e-4, 0.05, 0.40, 320, "v2_hp4"),
    (5e-4, 0.05, 0.40, 192, "v2_hp5"),
]


def train_variant(X, y, X_test, test_ids, lr, weight_decay, dropout, batch_size, name):
    print(f"\n{'=' * 60}")
    print(f"Training {name}")
    print(f"lr={lr}, wd={weight_decay}, dropout={dropout}, bs={batch_size}")
    print(f"{'=' * 60}")

    cfg = Config()
    cfg.lr = lr
    cfg.weight_decay = weight_decay
    cfg.dropout = dropout
    cfg.batch_size = batch_size
    cfg.model_dir = f"models/smoking_{name}"

    os.makedirs(cfg.model_dir, exist_ok=True)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_predictions = []
    fold_scores = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        train_dataset = SmokingDataset(X_train, y_train)
        val_dataset = SmokingDataset(X_val, y_val)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        model = SmokingClassifierImproved(
            input_dim=X_train.shape[1],
            hidden_dims=[512, 256, 128, 64],
            lr=lr,
            weight_decay=weight_decay,
            dropout=dropout,
        )

        checkpoint_callback = ModelCheckpoint(
            dirpath=f"{cfg.model_dir}/fold_{fold}",
            filename="best",
            monitor="val_auroc",
            mode="max",
            save_top_k=1,
        )

        early_stop = EarlyStopping(monitor="val_auroc", patience=15, mode="max")

        trainer = pl.Trainer(
            max_epochs=50,
            callbacks=[checkpoint_callback, early_stop],
            logger=CSVLogger("logs", name=f"{name}_fold{fold}"),
            deterministic=True,
            accelerator="auto",
            enable_progress_bar=False,
        )

        trainer.fit(model, train_loader, val_loader)

        best_model = SmokingClassifierImproved.load_from_checkpoint(
            checkpoint_callback.best_model_path, input_dim=X_train.shape[1], hidden_dims=[512, 256, 128, 64]
        )

        test_dataset = SmokingDataset(X_test)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        trainer_pred = pl.Trainer(accelerator="auto")
        preds = trainer_pred.predict(best_model, test_loader)
        preds = torch.cat(preds).numpy()

        fold_predictions.append(preds)
        fold_scores.append(checkpoint_callback.best_model_score.item())

    final_preds = np.mean(fold_predictions, axis=0)
    mean_cv = np.mean(fold_scores)

    print(f"{name} - Mean CV: {mean_cv:.5f}")

    return final_preds, mean_cv


def main():
    set_seed(42)
    pl.seed_everything(42, workers=True)

    cfg = Config()
    X, y, X_test, test_ids, scaler = load_and_preprocess_data(cfg)

    all_predictions = []
    all_scores = []

    for lr, wd, dropout, bs, name in HP_VARIANTS:
        preds, cv_score = train_variant(X, y, X_test, test_ids, lr, wd, dropout, bs, name)
        all_predictions.append(preds)
        all_scores.append(cv_score)

    print(f"\n{'=' * 60}")
    print("All Variant Results:")
    for i, (_, _, _, _, name) in enumerate(HP_VARIANTS):
        print(f"{name}: CV = {all_scores[i]:.5f}")
    print(f"{'=' * 60}")

    best_idx = np.argmax(all_scores)
    best_name = HP_VARIANTS[best_idx][4]
    print(f"\nBest variant: {best_name} with CV = {all_scores[best_idx]:.5f}")

    submission = pd.DataFrame({"id": test_ids, "smoking": all_predictions[best_idx]})
    submission.to_csv(f"data/smoking/submissions/submission_{best_name}.csv", index=False)
    print(f"Saved: submission_{best_name}.csv")


if __name__ == "__main__":
    main()
