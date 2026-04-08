# ============================================
# preprocess_brain.py
# Brain EEG Preprocessing Module
# ============================================

import os
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import List, Tuple
from functools import partial

class SleepData(Dataset):
    """
    Sleep dataset class for EEG processing and sliding window segmentation.
    """
    def __init__(self, data, labels, window_size=35, stride=1):
        """
        Initialize dataset.

        Args:
            data (np.ndarray): Raw EEG signal
            labels (np.ndarray): Corresponding labels
            window_size (int): Temporal window size
            stride (int): Stride for the sliding window
        """
        self.data = data
        self.labels = labels
        self.window_size = window_size
        self.stride = stride

        self.processed_data, self.processed_labels = self._sliding_window()

    def _sliding_window(self):
        """
        Apply sliding window over temporal EEG data.

        Returns:
            Tuple[np.ndarray, np.ndarray]: Segmented data and labels
        """
        total_samples, channels, time_points = self.data.shape
        processed_data, processed_labels = [], []

        for i in range(0, total_samples - self.window_size + 1, self.stride):
            window_data = self.data[i:i + self.window_size]
            window_label = self.labels[i + self.window_size // 2]
            processed_data.append(window_data)
            processed_labels.append(window_label)

        return np.array(processed_data), np.array(processed_labels)

    def __len__(self):
        return len(self.processed_labels)

    def __getitem__(self, idx):
        return torch.tensor(self.processed_data[idx], dtype=torch.float32), \
               torch.tensor(self.processed_labels[idx], dtype=torch.long)

    def normalization(self, method='z-score'):
        """
        Normalize data using z-score or min-max normalization.

        Args:
            method (str): 'z-score' or 'min-max'

        Returns:
            SleepData: The normalized dataset
        """
        if method == 'z-score':
            mean = self.data.mean(axis=(0, 2), keepdims=True)
            std = self.data.std(axis=(0, 2), keepdims=True)
            std[std == 0] = 1.0
            self.data = (self.data - mean) / std
        elif method == 'min-max':
            min_val = self.data.min(axis=(0, 2), keepdims=True)
            max_val = self.data.max(axis=(0, 2), keepdims=True)
            self.data = (self.data - min_val) / (max_val - min_val + 1e-8)

        self.processed_data, self.processed_labels = self._sliding_window()
        return self

def load_npz_files_brain(npz_files_pairs, two_d=True):
    """
    Load EEG data from left and right brain NPZ files.

    Args:
        npz_files_pairs (list): List of file pairs
        two_d (bool): Whether to reshape to 2D

    Returns:
        Tuple: left_brain_data, right_brain_data, labels
    """
    left_brain_data, right_brain_data, labels = [], [], []

    try:
        left_file = '/root/autodl-tmp/new/shhs1/ATTA/separated_data/left_brain_eeg.npz'
        right_file = '/root/autodl-tmp/new/shhs1/ATTA/separated_data/right_brain_eeg.npz'
        print(f"Loading files: {left_file} and {right_file}")

        left_data = np.load(left_file)
        right_data = np.load(right_file)

        def find_key(data, possible_keys):
            for key in possible_keys:
                if key in data.files:
                    return key
            return None

        left_eeg_key = find_key(left_data, ['left_eeg', 'EEGsample', 'resampled_EEG'])
        right_eeg_key = find_key(right_data, ['right_eeg', 'EEGsample', 'resampled_EEG'])
        label_key = find_key(left_data, ['labels', 'substate', 'y'])

        if left_eeg_key and label_key:
            left_eeg = left_data[left_eeg_key]
            labels_data = left_data[label_key]
            print(f"Left EEG shape: {left_eeg.shape}")
            print(f"Labels shape: {labels_data.shape}")
            left_brain_data.append(left_eeg)
            labels.append(labels_data)

        if right_eeg_key:
            right_eeg = right_data[right_eeg_key]
            print(f"Right EEG shape: {right_eeg.shape}")
            right_brain_data.append(right_eeg)

    except Exception as e:
        print(f"Error while loading EEG files: {e}")
        import traceback
        traceback.print_exc()

    return left_brain_data, right_brain_data, labels

def _get_brain_datasets(modals, npz_files_pairs, stride=35, two_d=True):
    """
    Generate dataset objects for left or right brain EEG.

    Args:
        modals (int): 0 for left brain, 1 for right brain
        npz_files_pairs (list): File paths
        stride (int): Sliding window stride
        two_d (bool): Whether to convert to 2D

    Returns:
        List[SleepData]: List of processed datasets
    """
    print(f"Calling _get_brain_datasets with modals={modals}")
    left_data, right_data, labels = load_npz_files_brain(npz_files_pairs, two_d=two_d)

    if len(left_data) == 0 or len(right_data) == 0 or len(labels) == 0:
        print("Warning: Empty data returned.")
        return []

    datasets = []
    try:
        if modals == 0:
            for d, l in zip(left_data, labels):
                print(f"Creating left brain dataset. Shape: {d.shape}, Labels: {l.shape}")
                datasets.append(SleepData(d, l, stride=stride))
        else:
            for d, l in zip(right_data, labels):
                print(f"Creating right brain dataset. Shape: {d.shape}, Labels: {l.shape}")
                datasets.append(SleepData(d, l, stride=stride))
    except Exception as e:
        print(f"Error while creating dataset: {e}")
        import traceback
        traceback.print_exc()

    print(f"{'Left' if modals == 0 else 'Right'} brain datasets created. Count: {len(datasets)}")
    return datasets

# Exported dataset loaders
get_left_brain_datasets = partial(_get_brain_datasets, 0)
get_right_brain_datasets = partial(_get_brain_datasets, 1)
