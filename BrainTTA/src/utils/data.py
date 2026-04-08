# ==========================================================
# utils/data.py
# Brain EEG Data Utility Module – MIT Summer Research Camp 2025
# ==========================================================

import numpy as np
import torch
from typing import Union, Tuple, List
from scipy import signal

class DataTransformer:
    """
    EEG signal transformation utility.

    Features:
    - Z-score and min-max normalization
    - Signal resampling
    - Bandpass filtering
    """

    @staticmethod
    def normalize(data: np.ndarray, method: str = 'z-score') -> np.ndarray:
        if method == 'z-score':
            mean = np.mean(data, axis=(0, 2), keepdims=True)
            std = np.std(data, axis=(0, 2), keepdims=True)
            std[std == 0] = 1.0
            return (data - mean) / std
        elif method == 'min-max':
            min_val = np.min(data, axis=(0, 2), keepdims=True)
            max_val = np.max(data, axis=(0, 2), keepdims=True)
            return (data - min_val) / (max_val - min_val + 1e-8)
        else:
            raise ValueError(f"Unsupported normalization method: {method}")

    @staticmethod
    def resample(data: np.ndarray, target_length: int = 300, axis: int = -1) -> np.ndarray:
        resampled_data = np.zeros_like(data)
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                resampled_data[i, j] = signal.resample(data[i, j], target_length)
        return resampled_data

    @staticmethod
    def bandpass_filter(data: np.ndarray, low_freq: float = 0.5, high_freq: float = 30.0, fs: float = 100.0) -> np.ndarray:
        filtered_data = np.zeros_like(data)
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                sos = signal.butter(
                    N=6,
                    Wn=[low_freq, high_freq],
                    btype='band',
                    fs=fs,
                    output='sos'
                )
                filtered_data[i, j] = signal.sosfilt(sos, data[i, j])
        return filtered_data

class SleepData:
    """
    Torch-compatible dataset class for preprocessed EEG signal windows.
    """

    def __init__(self, data: Union[np.ndarray, torch.Tensor], labels: Union[np.ndarray, torch.Tensor], window_size: int = 35, stride: int = 1):
        self.data = data.numpy() if torch.is_tensor(data) else data
        self.labels = labels.numpy() if torch.is_tensor(labels) else labels

        self.data = DataTransformer.normalize(self.data)
        self.data = DataTransformer.resample(self.data)
        self.data = DataTransformer.bandpass_filter(self.data)

        self.window_size = window_size
        self.stride = stride
        self.windowed_data, self.windowed_labels = self._create_windows()

    def _create_windows(self) -> Tuple[np.ndarray, np.ndarray]:
        total_samples, channels, time_points = self.data.shape
        windowed_data = []
        windowed_labels = []

        for i in range(0, total_samples - self.window_size + 1, self.stride):
            window = self.data[i:i + self.window_size]
            label = self.labels[i + self.window_size // 2]
            windowed_data.append(window)
            windowed_labels.append(label)

        return np.array(windowed_data), np.array(windowed_labels)

    def __len__(self) -> int:
        return len(self.windowed_labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.tensor(self.windowed_data[idx], dtype=torch.float32),
            torch.tensor(self.windowed_labels[idx], dtype=torch.long)
        )

def load_sleep_data(file_path: str, normalize: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load EEG data from NPZ file with automatic key matching.
    """
    data = np.load(file_path)

    data_keys = ['EEGsample', 'left_eeg', 'right_eeg', 'resampled_EEG']
    label_keys = ['substate', 'labels', 'y']

    def find_key(keys, data_dict):
        for key in keys:
            if key in data_dict.files:
                return key
        return None

    data_key = find_key(data_keys, data)
    label_key = find_key(label_keys, data)

    if not data_key or not label_key:
        raise ValueError("Could not find appropriate keys in file.")

    eeg_data = data[data_key]
    labels = data[label_key].squeeze()

    if normalize:
        eeg_data = DataTransformer.normalize(eeg_data)

    return eeg_data, labels

def main():
    """
    Example test script for data utility functions.
    """
    data_path = '/path/to/eeg/data.npz'
    try:
        eeg_data, labels = load_sleep_data(data_path)
        dataset = SleepData(eeg_data, labels)
        print(f"Dataset size: {len(dataset)}")
        print(f"First item shape: {dataset[0][0].shape}")
        print(f"First item label: {dataset[0][1]}")
    except Exception as e:
        print(f"Data loading failed: {e}")

if __name__ == "__main__":
    main()
