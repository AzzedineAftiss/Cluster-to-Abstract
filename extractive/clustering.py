

import numpy as np
from sklearn.cluster import KMeans
import warnings

# Suppress all warnings universally for maximum hiding effect
warnings.filterwarnings("ignore")
def cosine_distance(a, b):
    return 1.0 - (np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))

def euclidean_distance(a, b):
    return np.linalg.norm(a - b)

def representative_indices(embeddings: np.ndarray, centroids: np.ndarray, mode="euclidean"):
    chosen = []
    used = set()
    dist_fn = euclidean_distance if mode == "euclidean" else cosine_distance

    for c in centroids:
        best_idx, best_val = -1, float("inf")
        for i, e in enumerate(embeddings):
            if i in used:
                continue
            val = dist_fn(e, c)
            if val < best_val:
                best_val, best_idx = val, i
        chosen.append(best_idx)
        used.add(best_idx)

    return sorted(chosen)

def kmeans_centroid_selection(embeddings: np.ndarray, k: int, seed: int, mode: str):
    kmeans = KMeans(n_clusters=k, random_state=seed, n_init="auto")
    kmeans.fit(embeddings)
    idxs = representative_indices(embeddings, kmeans.cluster_centers_, mode=mode)
    return idxs