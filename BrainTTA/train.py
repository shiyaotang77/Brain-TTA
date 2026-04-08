# ==============================================================
# train.py
# Brain EEG Classification – Training Module
# MIT Summer Research Camp 2025
# ==============================================================

import os
import time
import numpy as np
import torch
import pytorch_lightning as pl
import torchmetrics
from torch import optim
from torch.nn import functional as fn
from torch.utils.data import DataLoader, Subset
from pytorch_lightning.callbacks import EarlyStopping
from pytorch_lightning.loggers import TensorBoardLogger

from src.models.brain_tta import BrainTTA
from src.utils.data import EEGDataProcessor, EEGDataset


# --------------------------------------------------------------
# Utility: Set random seed for reproducibility
# --------------------------------------------------------------
def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    pl.seed_everything(seed)
    print(f"Random seed set to: {seed}")


# --------------------------------------------------------------
# Model Wrapper for PyTorch Lightning
# --------------------------------------------------------------
class ModelWrapper(pl.LightningModule):
    def __init__(self, window_size=35, learning_rate=1e-4, save_path=None):
        super().__init__()
        self.model = BrainTTA(window_size=window_size, num_classes=2)
        self.learning_rate = learning_rate
        self.save_path = save_path
        self.best_val_f1 = 0.0

        self.train_acc = torchmetrics.Accuracy(task='binary')
        self.train_f1 = torchmetrics.F1Score(task='binary')
        self.val_acc = torchmetrics.Accuracy(task='binary')
        self.val_f1 = torchmetrics.F1Score(task='binary')

    def forward(self, x):
        return self.model(x)

    def configure_optimizers(self):
        return optim.Adam(self.parameters(), lr=self.learning_rate)

    def training_step(self, batch, batch_idx):
        x, y = batch
        preds = self.model(x)
        preds = preds.view(preds.size(0), -1) if preds.dim() > 2 else preds
        preds = preds[:, :2] if preds.size(1) > 2 else preds
        loss = fn.cross_entropy(preds, y, weight=torch.tensor([1.0, 1.5]).to(self.device))
        self.log("train_loss", loss)
        self.train_acc(torch.argmax(preds, dim=1), y)
        self.train_f1(torch.argmax(preds, dim=1), y)
        return loss

    def training_epoch_end(self, outputs):
        self.log("train_acc", self.train_acc.compute())
        self.log("train_f1", self.train_f1.compute())
        self.train_acc.reset()
        self.train_f1.reset()

    def validation_step(self, batch, batch_idx):
        x, y = batch
        preds = self.model(x)
        preds = preds.view(preds.size(0), -1) if preds.dim() > 2 else preds
        preds = preds[:, :2] if preds.size(1) > 2 else preds
        loss = fn.cross_entropy(preds, y)
        self.log("val_loss", loss)
        self.val_acc(torch.argmax(preds, dim=1), y)
        self.val_f1(torch.argmax(preds, dim=1), y)
        return {'val_loss': loss}

    def validation_epoch_end(self, outputs):
        avg_loss = torch.stack([x['val_loss'] for x in outputs]).mean()
        val_f1 = self.val_f1.compute()
        self.log("val_acc", self.val_acc.compute())
        self.log("val_f1", val_f1)
        if self.save_path and val_f1 > self.best_val_f1:
            self.best_val_f1 = val_f1
            torch.save(self.state_dict(), self.save_path)
            print(f"Model saved to {self.save_path}, F1: {val_f1:.4f}")
        self.val_acc.reset()
        self.val_f1.reset()


# --------------------------------------------------------------
# Cross-validated Training Function
# --------------------------------------------------------------
def train_brain_eeg_model(
    data_path,
    batch_size=32,
    epochs=50,
    window_size=35,
    learning_rate=1e-4,
    num_folds=5
):
    set_seed(42)
    eeg_data, labels = EEGDataProcessor.load_data(data_path)
    windowed_data, windowed_labels = EEGDataProcessor.sliding_window(
        eeg_data, labels, window_size=window_size
    )
    dataset = EEGDataset(windowed_data, windowed_labels)
    fold_size = len(dataset) // num_folds

    for fold in range(num_folds):
        print(f"\n===== Fold {fold+1}/{num_folds} =====")
        val_indices = list(range(fold * fold_size, (fold + 1) * fold_size))
        train_indices = [i for i in range(len(dataset)) if i not in val_indices]

        train_loader = DataLoader(Subset(dataset, train_indices), batch_size=batch_size, shuffle=True, num_workers=4)
        val_loader = DataLoader(Subset(dataset, val_indices), batch_size=batch_size, num_workers=4)

        model_path = f'saved_models/brain_model_fold{fold+1}.pth'
        os.makedirs(os.path.dirname(model_path), exist_ok=True)

        model = ModelWrapper(window_size=window_size, learning_rate=learning_rate, save_path=model_path)
        logger = TensorBoardLogger(save_dir='./logs', name=f'brain_eeg_fold{fold+1}')
        early_stop = EarlyStopping(monitor='val_f1', mode='max', patience=5)

        trainer = pl.Trainer(
            max_epochs=epochs,
            logger=logger,
            callbacks=[early_stop],
            accelerator='gpu' if torch.cuda.is_available() else 'cpu'
        )

        trainer.fit(model, train_loader, val_loader)


# --------------------------------------------------------------
# Main Execution Entry Point
# --------------------------------------------------------------
def main():
    data_path = 'path/to/your/eeg_data.npz'
    train_brain_eeg_model(
        data_path=data_path,
        batch_size=32,
        epochs=50,
        window_size=35,
        learning_rate=1e-4,
        num_folds=5
    )

if __name__ == "__main__":
    main()
