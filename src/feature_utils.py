"""
Shared feature loading and preprocessing utilities.

Centralises the duplicated load_cached_features / prepare_features_* logic
that previously lived in every root-level script.
"""

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from typing import Dict, List, Tuple, Optional


def load_cached_features(
    samples,
    cache,
) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """
    Load pre-extracted features from cache for a list of SampleMetadata.

    Only samples whose cache key exists are included; uncached samples are
    silently skipped (they would need audio re-extraction first).

    Returns:
        features: dict with keys "classical", "embedding", "articulatory", "glottal"
        labels:   int array, 1=PD 0=HC
        subject_ids: str array
    """
    all_c, all_e, all_a, all_g = [], [], [], []
    all_labels, all_subject_ids = [], []

    for sample in samples:
        if sample.chunk_idx >= 0:
            cache_key = (
                f"{sample.dataset}_{sample.subject_id}"
                f"_{sample.speech_task}_c{sample.chunk_idx}"
            )
        else:
            cache_key = f"{sample.dataset}_{sample.subject_id}_{sample.speech_task}"

        if not cache.has(cache_key):
            continue

        feats = cache.load(cache_key)
        all_c.append(feats["classical"])
        all_e.append(feats["embedding"])
        all_a.append(feats["articulatory"])
        all_g.append(feats["glottal"])
        all_labels.append(1 if sample.is_pd else 0)
        all_subject_ids.append(sample.subject_id)

    return (
        {
            "classical": np.array(all_c),
            "embedding": np.array(all_e),
            "articulatory": np.array(all_a),
            "glottal": np.array(all_g),
        },
        np.array(all_labels),
        np.array(all_subject_ids),
    )


def prepare_features_fit(
    features: Dict[str, np.ndarray],
    pca_dim: int = 50,
) -> Tuple[np.ndarray, dict]:
    """
    Fit per-branch StandardScalers + PCA on embeddings, then concatenate.

    Returns:
        X:       (n_samples, total_dim) float array ready for a classifier
        scalers: dict of fitted scalers (pass to prepare_features_transform)
    """
    scalers: dict = {}
    processed: dict = {}

    for branch in ["classical", "articulatory", "glottal"]:
        scaler = StandardScaler()
        processed[branch] = scaler.fit_transform(features[branch])
        scalers[branch] = scaler

    # Embedding branch: scale then PCA
    emb_scaler = StandardScaler()
    emb_scaled = emb_scaler.fit_transform(features["embedding"])
    n_components = min(pca_dim, emb_scaled.shape[0] - 1, emb_scaled.shape[1])
    pca = PCA(n_components=n_components, random_state=42)
    processed["embedding"] = pca.fit_transform(emb_scaled)
    scalers["embedding"] = emb_scaler
    scalers["pca"] = pca

    X = np.hstack([
        processed["classical"],
        processed["embedding"],
        processed["articulatory"],
        processed["glottal"],
    ])
    return X, scalers


def prepare_features_transform(
    features: Dict[str, np.ndarray],
    scalers: dict,
) -> np.ndarray:
    """
    Apply previously fitted scalers/PCA to a new feature set.

    Args:
        features: same structure as returned by load_cached_features
        scalers:  dict returned by prepare_features_fit
    Returns:
        X: (n_samples, total_dim) float array
    """
    processed: dict = {}

    for branch in ["classical", "articulatory", "glottal"]:
        processed[branch] = scalers[branch].transform(features[branch])

    emb_scaled = scalers["embedding"].transform(features["embedding"])
    processed["embedding"] = scalers["pca"].transform(emb_scaled)

    return np.hstack([
        processed["classical"],
        processed["embedding"],
        processed["articulatory"],
        processed["glottal"],
    ])
