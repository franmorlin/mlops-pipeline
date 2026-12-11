import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def evaluate_model(model: KMeans, features: np.ndarray) -> dict:
    inertia = float(model.inertia_)
    sil = float(silhouette_score(features, model.labels_))
    return {
        "inertia": round(inertia, 4),
        "silhouette_score": round(sil, 4),
        "n_clusters": int(model.n_clusters),
    }
