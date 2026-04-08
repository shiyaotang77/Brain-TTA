# ==============================================================
# cross_domain_evaluation.py
# Brain EEG Classification – Cross-Domain Evaluation Module
# MIT Summer Research Camp 2025
# ==============================================================

import os
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix
)
import matplotlib.pyplot as plt

from src.models.brain_tta import BrainTTA
from src.utils.data import EEGDataProcessor, EEGDataset


# --------------------------------------------------------------
# Cross-domain Evaluation Class
# --------------------------------------------------------------
class CrossDomainEvaluator:
    def __init__(self, left_model_path: str, right_model_path: str, data_path: str):
        self.left_model_path = left_model_path
        self.right_model_path = right_model_path
        self.data_path = data_path
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.left_model = self._load_model(self.left_model_path)
        self.right_model = self._load_model(self.right_model_path)

    def _load_model(self, model_path: str) -> torch.nn.Module:
        model = BrainTTA()
        state_dict = torch.load(model_path, map_location=self.device)
        model.load_state_dict(state_dict)
        model.to(self.device)
        model.eval()
        return model

    def prepare_datasets(self, window_size: int = 35):
        eeg_data, labels = EEGDataProcessor.load_data(self.data_path)
        windowed_data, windowed_labels = EEGDataProcessor.sliding_window(
            eeg_data, labels, window_size=window_size
        )
        half_channels = windowed_data.shape[1] // 2
        left_data = windowed_data[:, :half_channels, :]
        right_data = windowed_data[:, half_channels:, :]
        return EEGDataset(left_data, windowed_labels), EEGDataset(right_data, windowed_labels)

    def cross_domain_predict(self, source_model, target_dataset):
        loader = torch.utils.data.DataLoader(target_dataset, batch_size=32, shuffle=False)
        true_labels, predicted_labels = [], []

        with torch.no_grad():
            for data, labels in loader:
                data = data.to(self.device)
                outputs = source_model(data)
                outputs = outputs.view(outputs.size(0), -1) if outputs.dim() > 2 else outputs
                outputs = outputs[:, :2] if outputs.size(1) > 2 else outputs
                _, preds = torch.max(outputs, 1)
                true_labels.extend(labels.numpy())
                predicted_labels.extend(preds.cpu().numpy())

        return true_labels, predicted_labels

    def evaluate(self):
        left_dataset, right_dataset = self.prepare_datasets()
        l2r_true, l2r_pred = self.cross_domain_predict(self.left_model, right_dataset)
        r2l_true, r2l_pred = self.cross_domain_predict(self.right_model, left_dataset)

        metrics = {
            'left_to_right': self._compute_metrics(l2r_true, l2r_pred),
            'right_to_left': self._compute_metrics(r2l_true, r2l_pred)
        }

        self._plot_confusion_matrix(l2r_true, l2r_pred, 'Left to Right')
        self._plot_confusion_matrix(r2l_true, r2l_pred, 'Right to Left')

        return metrics

    def _compute_metrics(self, y_true, y_pred):
        return {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='weighted'),
            'recall': recall_score(y_true, y_pred, average='weighted'),
            'f1_score': f1_score(y_true, y_pred, average='weighted')
        }

    def _plot_confusion_matrix(self, y_true, y_pred, title):
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(8, 6))
        plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        plt.title(f'Confusion Matrix - {title}')
        plt.colorbar()

        classes = ['Normal', 'Abnormal']
        tick_marks = np.arange(len(classes))
        plt.xticks(tick_marks, classes, rotation=45)
        plt.yticks(tick_marks, classes)

        thresh = cm.max() / 2.
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(j, i, f"{cm[i, j]}\n{cm[i, j]/np.sum(cm)*100:.2f}%",
                         ha="center", color="white" if cm[i, j] > thresh else "black")

        plt.tight_layout()
        plt.ylabel('True label')
        plt.xlabel('Predicted label')
        os.makedirs('results', exist_ok=True)
        plt.savefig(f'results/confusion_matrix_{title.replace(" ", "_")}.png')
        plt.close()


# --------------------------------------------------------------
# Main Entry Point for Cross-Domain Evaluation
# --------------------------------------------------------------
def main():
    left_model_path = 'saved_models/left_brain_model.pth'
    right_model_path = 'saved_models/right_brain_model.pth'
    data_path = 'path/to/your/eeg/data.npz'

    evaluator = CrossDomainEvaluator(left_model_path, right_model_path, data_path)
    results = evaluator.evaluate()

    for domain, metrics in results.items():
        print(f"\n{domain.replace('_', ' ').title()} Performance:")
        for metric, value in metrics.items():
            print(f"{metric.capitalize()}: {value:.4f}")

if __name__ == "__main__":
    main()
