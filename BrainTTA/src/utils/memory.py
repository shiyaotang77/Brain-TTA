# ==========================================================
# memory.py
# Brain EEG Memory Management Module – MIT Summer Research Camp 2025
# ==========================================================

import numpy as np
from typing import List, Optional
from sklearn.metrics import pairwise_distances

class Memory:
    """
    Adaptive memory management system for brain EEG classification.

    Attributes:
        memory_size (int): Maximum number of stored feature vectors
        features (np.ndarray): Stored feature vectors
        labels (np.ndarray): Corresponding labels
    """

    def __init__(self, memory_size: int = 560):
        """
        Initialize the memory buffer.

        Args:
            memory_size (int): Maximum capacity of memory
        """
        self.memory_size = memory_size
        self.features = np.empty((0, 0))
        self.labels = np.empty((0,))

    def push(self, new_features: np.ndarray, new_labels: np.ndarray):
        """
        Add new feature vectors to the memory buffer.

        Args:
            new_features (np.ndarray): Feature vectors to be stored
            new_labels (np.ndarray): Corresponding labels
        """
        new_features = np.atleast_2d(new_features)
        new_labels = np.atleast_1d(new_labels)

        if self.features.size == 0:
            self.features = new_features
            self.labels = new_labels
            return

        total = self.features.shape[0] + new_features.shape[0]
        if total > self.memory_size:
            replace_idx = self._select_replacement_indices(
                new_features,
                self.memory_size - new_features.shape[0]
            )
            self.features = np.concatenate([self.features[replace_idx], new_features])
            self.labels = np.concatenate([self.labels[replace_idx], new_labels])
        else:
            self.features = np.concatenate([self.features, new_features])
            self.labels = np.concatenate([self.labels, new_labels])

    def _select_replacement_indices(self, new_features: np.ndarray, target_size: int) -> np.ndarray:
        """
        Select memory indices for replacement based on diversity.

        Returns:
            np.ndarray: Indices of vectors to keep
        """
        if target_size <= 0:
            return np.array([])

        distances = pairwise_distances(self.features, new_features)
        min_distances = distances.min(axis=1)
        sorted_indices = np.argsort(min_distances)[::-1]
        return sorted_indices[:target_size]

    def get_neighbours(self, query_features: np.ndarray, k: int = 70) -> Optional[np.ndarray]:
        """
        Retrieve k-nearest neighbors from memory.

        Args:
            query_features (np.ndarray): Query features
            k (int): Number of neighbors

        Returns:
            Optional[np.ndarray]: Neighbor feature vectors
        """
        if self.features.size == 0 or query_features.size == 0:
            return None

        query_features = np.atleast_2d(query_features)
        distances = pairwise_distances(self.features, query_features)
        neighbor_indices = np.argpartition(distances, k)[:k]
        return self.features[neighbor_indices]

    def clear(self):
        """Clear all stored features and labels."""
        self.features = np.empty((0, 0))
        self.labels = np.empty((0,))

    def __len__(self):
        """Return the number of stored feature vectors."""
        return self.features.shape[0]

def similarity_metric(prob1, prob2, epsilon=1e-10):
    """
    Calculate similarity using Kullback-Leibler divergence.

    Args:
        prob1 (np.ndarray): First probability distribution
        prob2 (np.ndarray): Second probability distribution

    Returns:
        float: Similarity score
    """
    def kl_divergence(p, q):
        return np.sum(np.where(p != 0, p * np.log(p / (q + epsilon)), 0))

    return 1.0 / (kl_divergence(prob1, prob2) + epsilon)

def adaptive_memory_update(
    memory_left: Memory,
    memory_right: Memory,
    features_left: np.ndarray,
    features_right: np.ndarray,
    labels_left: np.ndarray,
    labels_right: np.ndarray
):
    """
    Update left and right memory modules with new features and labels.
    """
    memory_left.push(features_left, labels_left)
    memory_right.push(features_right, labels_right)

def main():
    """
    Demonstration of memory functionality.
    """
    memory = Memory(memory_size=100)

    features = np.random.rand(50, 10)
    labels = np.random.randint(0, 2, 50)

    memory.push(features, labels)

    query_features = np.random.rand(1, 10)
    neighbors = memory.get_neighbours(query_features)

    print(f"Memory Size: {len(memory)}")
    print(f"Neighbor Features Shape: {neighbors.shape if neighbors is not None else 'None'}")

if __name__ == "__main__":
    main()



Smart Feature Retention: Avoids memory overflow with adaptive replacement
Similarity-Driven Retrieval: Uses distance-based logic for high-quality sample reuse
Test-Time Utility: Especially useful in TTA (Test-Time Adaptation) settings
Flexible + Extensible: Can support multi-modal or time-series feature storage
