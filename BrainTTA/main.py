# ==============================================================
# main.py
# Brain EEG Classification – Main Pipeline (MIT Summer Research Camp 2025)
# ==============================================================

import os
import argparse
import logging
import torch
import numpy as np
import pytorch_lightning as pl

from src.utils.data import EEGDataProcessor, EEGDataset
from train import train_brain_eeg_model
from cross_domain_evaluation import CrossDomainEvaluator


# --------------------------------------------------------------
# Research Pipeline Class
# --------------------------------------------------------------
class ResearchPipeline:
    """
    Research pipeline for end-to-end EEG signal classification.

    Components:
    - Data loading and preprocessing
    - Model training (multi-fold)
    - Cross-domain evaluation and logging
    """

    def __init__(self, config):
        self.config = config
        self.setup_logging()
        self.logger = logging.getLogger(__name__)

    def setup_logging(self):
        log_dir = os.path.join(self.config.output_dir, 'logs')
        os.makedirs(log_dir, exist_ok=True)
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(os.path.join(log_dir, 'research_pipeline.log')),
                logging.StreamHandler()
            ]
        )

    def prepare_data(self):
        self.logger.info(f"Loading data from: {self.config.data_path}")
        try:
            eeg_data, labels = EEGDataProcessor.load_data(self.config.data_path)
            dataset = EEGDataset(eeg_data, labels)
            self.logger.info(f"Data loaded successfully. Dataset size: {len(dataset)}")
            return dataset
        except Exception as e:
            self.logger.error(f"Data preparation failed: {e}")
            raise

    def train_models(self, dataset):
        self.logger.info("Starting model training")
        model_dir = os.path.join(self.config.output_dir, 'models')
        os.makedirs(model_dir, exist_ok=True)

        train_brain_eeg_model(
            data_path=self.config.data_path,
            batch_size=self.config.batch_size,
            epochs=self.config.epochs,
            window_size=self.config.window_size,
            learning_rate=self.config.learning_rate,
            num_folds=self.config.num_folds
        )

        # Assumes fold 1 is left brain, fold 2 is right brain
        trained_models = {
            'left_model': os.path.join(model_dir, 'brain_model_fold1.pth'),
            'right_model': os.path.join(model_dir, 'brain_model_fold2.pth')
        }

        self.logger.info("Model training completed")
        return trained_models

    def evaluate_models(self, trained_models):
        self.logger.info("Starting cross-domain evaluation")
        eval_dir = os.path.join(self.config.output_dir, 'evaluation')
        os.makedirs(eval_dir, exist_ok=True)

        evaluator = CrossDomainEvaluator(
            left_model_path=trained_models['left_model'],
            right_model_path=trained_models['right_model'],
            data_path=self.config.data_path
        )

        results = evaluator.evaluate()

        self.logger.info("Evaluation completed")
        return results

    def run(self):
        self.logger.info("Launching EEG Classification Research Pipeline")
        try:
            dataset = self.prepare_data()
            trained_models = self.train_models(dataset)
            evaluation_results = self.evaluate_models(trained_models)
            self._log_results(evaluation_results)
            self.logger.info("Pipeline completed successfully")
        except Exception as e:
            self.logger.error(f"Pipeline execution failed: {e}")
            raise

    def _log_results(self, results):
        log_file = os.path.join(self.config.output_dir, 'evaluation', 'results_summary.txt')
        with open(log_file, 'w') as f:
            f.write("MIT Summer Research Camp – EEG Classification Results\n")
            f.write("=" * 50 + "\n\n")
            for model, metrics in results.items():
                f.write(f"{model.replace('_', ' ').title()}:\n")
                for metric, value in metrics.items():
                    f.write(f"  {metric.capitalize()}: {value:.4f}\n")
                f.write("\n")


# --------------------------------------------------------------
# Argument Parser
# --------------------------------------------------------------
def parse_arguments():
    parser = argparse.ArgumentParser(description="EEG Classification – MIT Summer Research Camp")
    parser.add_argument('--data_path', type=str, default='path/to/your/eeg/data.npz', help='EEG data path')
    parser.add_argument('--window_size', type=int, default=35, help='Sliding window size')
    parser.add_argument('--batch_size', type=int, default=32, help='Training batch size')
    parser.add_argument('--epochs', type=int, default=50, help='Training epochs')
    parser.add_argument('--learning_rate', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--num_folds', type=int, default=5, help='Cross-validation folds')
    parser.add_argument('--output_dir', type=str, default='research_output', help='Output directory')
    return parser.parse_args()


# --------------------------------------------------------------
# Main Function
# --------------------------------------------------------------
def main():
    pl.seed_everything(42)
    config = parse_arguments()
    os.makedirs(config.output_dir, exist_ok=True)
    pipeline = ResearchPipeline(config)
    pipeline.run()


if __name__ == "__main__":
    main()
