"""
Feature caching, loading, and per-branch preprocessing.

`FeatureCache` saves the four-branch feature dict for each audio chunk to
disk so the expensive wav2vec2 pass only runs once. `prepare_features_*`
applies per-branch standardization (and PCA on the embedding branch) so
the 768-dim wav2vec2 output does not drown out the 10-20 dim articulatory
and glottal branches.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# Disk-backed cache for per-chunk feature vectors
# ---------------------------------------------------------------------------

class FeatureCache:
    """Disk-backed cache: one .npz per audio chunk holding the four feature branches."""

    def __init__(self, cache_dir: Path):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def get_cache_path(self, audio_id: str) -> Path:
        return self.cache_dir / f"{audio_id}.npz"

    def has(self, audio_id: str) -> bool:
        return self.get_cache_path(audio_id).exists()

    def save(self, audio_id: str, features: Dict[str, np.ndarray]) -> None:
        np.savez(self.get_cache_path(audio_id), **features)

    def load(self, audio_id: str) -> Dict[str, np.ndarray]:
        data = np.load(self.get_cache_path(audio_id))
        return dict(data)


# ---------------------------------------------------------------------------
# Loading cached features back into branch-keyed arrays
# ---------------------------------------------------------------------------

def cache_key_for_sample(sample) -> str:
    """Cache key matching the chunk-aware naming used during extraction."""
    if sample.chunk_idx >= 0:
        return f"{sample.dataset}_{sample.subject_id}_{sample.speech_task}_c{sample.chunk_idx}"
    return f"{sample.dataset}_{sample.subject_id}_{sample.speech_task}"


def load_cached_features(
    samples,
    cache: FeatureCache,
) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """
    Load cached four-branch features for `samples`.

    Samples whose cache key is missing are silently skipped so the caller can
    re-extract them upstream if needed.

    Returns
    -------
    features    dict with keys "classical", "embedding", "articulatory", "glottal"
    labels      int array, 1=PD 0=HC
    severities  float array of Hoehn & Yahr scores
    subject_ids object array of subject identifiers
    """
    all_c, all_e, all_a, all_g = [], [], [], []
    all_labels, all_sev, all_sids = [], [], []

    for sample in samples:
        key = cache_key_for_sample(sample)
        if not cache.has(key):
            continue

        feats = cache.load(key)
        all_c.append(feats["classical"])
        all_e.append(feats["embedding"])
        all_a.append(feats["articulatory"])
        all_g.append(feats["glottal"])
        all_labels.append(1 if sample.is_pd else 0)
        all_sev.append(float(sample.hoehn_yahr))
        all_sids.append(sample.subject_id)

    features = {
        "classical": np.array(all_c),
        "embedding": np.array(all_e),
        "articulatory": np.array(all_a),
        "glottal": np.array(all_g),
    }
    return (
        features,
        np.array(all_labels, dtype=np.int64),
        np.array(all_sev, dtype=np.float32),
        np.array(all_sids),
    )


# ---------------------------------------------------------------------------
# Per-branch standardization + PCA on embeddings
# ---------------------------------------------------------------------------

def prepare_features_fit(
    features: Dict[str, np.ndarray],
    pca_dim: int = 50,
) -> Tuple[np.ndarray, dict]:
    """
    Fit per-branch StandardScalers (and PCA on the embedding branch),
    then return the concatenated feature matrix plus the fitted scalers.
    """
    scalers: dict = {}
    processed: dict = {}

    for branch in ("classical", "articulatory", "glottal"):
        scaler = StandardScaler()
        processed[branch] = scaler.fit_transform(features[branch])
        scalers[branch] = scaler

    emb_scaler = StandardScaler()
    emb_scaled = emb_scaler.fit_transform(features["embedding"])
    n_components = min(pca_dim, emb_scaled.shape[0] - 1, emb_scaled.shape[1])
    pca = PCA(n_components=max(1, n_components), random_state=42)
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
    """Apply previously fitted scalers/PCA to a new feature set."""
    processed: dict = {}
    for branch in ("classical", "articulatory", "glottal"):
        processed[branch] = scalers[branch].transform(features[branch])

    emb_scaled = scalers["embedding"].transform(features["embedding"])
    processed["embedding"] = scalers["pca"].transform(emb_scaled)

    return np.hstack([
        processed["classical"],
        processed["embedding"],
        processed["articulatory"],
        processed["glottal"],
    ])
