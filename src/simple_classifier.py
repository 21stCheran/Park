"""
sklearn classifiers for the Italian PVS detection task.

The dataset has 61 subjects, which is far too small for deep learning to
generalise. Per-branch normalization + PCA on the wav2vec2 embedding
(to keep its 768-dim signal from drowning out the 10-20 dim articulatory
and glottal branches) feeds a lightweight ensemble of tree-based models.

Best subject-level LOSO result on Italian PVS: ~91.8% (56/61) using a
soft-voting ensemble of RandomForest + GradientBoosting + ExtraTrees.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


# ---------------------------------------------------------------------------
# Classifier factory
# ---------------------------------------------------------------------------

def build_classifier(clf_type: str):
    """Return an unfitted sklearn estimator for the given short name."""
    if clf_type == "logistic":
        return LogisticRegression(
            class_weight="balanced", max_iter=2000,
            C=0.1, solver="saga", penalty="l1", random_state=42,
        )
    if clf_type == "svm":
        return SVC(
            class_weight="balanced", kernel="rbf",
            C=1.0, probability=True, random_state=42,
        )
    if clf_type == "rf":
        return RandomForestClassifier(
            n_estimators=200, class_weight="balanced",
            max_depth=5, min_samples_leaf=3, random_state=42,
        )
    if clf_type == "gb":
        return GradientBoostingClassifier(
            n_estimators=100, max_depth=3, min_samples_leaf=3,
            subsample=0.8, random_state=42,
        )
    if clf_type == "ensemble_rf_gb_et":
        # Best ensemble for Italian PVS (~91.8% LOSO subject accuracy)
        return VotingClassifier(
            estimators=[
                ("rf", RandomForestClassifier(
                    n_estimators=200, max_depth=5, min_samples_leaf=2,
                    class_weight="balanced", random_state=42, n_jobs=-1,
                )),
                ("gb", GradientBoostingClassifier(
                    n_estimators=200, max_depth=3, learning_rate=0.05,
                    subsample=0.8, random_state=42,
                )),
                ("et", ExtraTreesClassifier(
                    n_estimators=200, max_depth=5, min_samples_leaf=2,
                    class_weight="balanced", random_state=42, n_jobs=-1,
                )),
            ],
            voting="soft",
        )
    raise ValueError(f"Unknown classifier type: {clf_type}")


# ---------------------------------------------------------------------------
# Wrapper that handles per-branch preprocessing
# ---------------------------------------------------------------------------

class SimpleClassifier:
    """sklearn classifier with per-branch normalization and PCA on embeddings."""

    def __init__(
        self,
        classifier_type: str = "ensemble_rf_gb_et",
        output_dir: Optional[Path] = None,
        pca_embedding_dim: int = 50,
    ):
        self.classifier_type = classifier_type
        self.output_dir = Path(output_dir) if output_dir is not None else Path("outputs")
        self.pca_embedding_dim = pca_embedding_dim

        self.scalers: Dict[str, StandardScaler] = {}
        self.pca: Optional[PCA] = None
        self.clf = build_classifier(classifier_type)

    def prepare_features(
        self,
        features: Dict[str, np.ndarray],
        fit: bool = False,
    ) -> np.ndarray:
        """Per-branch standardize + PCA on embedding, then concatenate."""
        parts = []
        for branch in ("classical", "embedding", "articulatory", "glottal"):
            data = features[branch]
            if fit:
                scaler = StandardScaler()
                data = scaler.fit_transform(data)
                self.scalers[branch] = scaler
            else:
                data = self.scalers[branch].transform(data)

            if branch == "embedding" and self.pca_embedding_dim > 0:
                if fit:
                    n = min(self.pca_embedding_dim, data.shape[0] - 1, data.shape[1])
                    self.pca = PCA(n_components=max(1, n), random_state=42)
                    data = self.pca.fit_transform(data)
                else:
                    data = self.pca.transform(data)

            parts.append(data)
        return np.hstack(parts)

    def fit(self, features: Dict[str, np.ndarray], labels: np.ndarray) -> "SimpleClassifier":
        X = self.prepare_features(features, fit=True)
        self.clf.fit(X, labels)
        return self

    def predict(self, features: Dict[str, np.ndarray]) -> np.ndarray:
        return self.clf.predict(self.prepare_features(features, fit=False))

    def predict_proba(self, features: Dict[str, np.ndarray]) -> np.ndarray:
        X = self.prepare_features(features, fit=False)
        if hasattr(self.clf, "predict_proba"):
            return self.clf.predict_proba(X)[:, 1]
        return self.clf.decision_function(X)

    def save(self, path: Optional[Path] = None) -> Path:
        """Persist classifier + scalers + PCA to a single pickle file."""
        path = Path(path) if path is not None else self.output_dir / "classifier.pkl"
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "classifier": self.clf,
            "scalers": {**self.scalers, "pca": self.pca},
            "classifier_type": self.classifier_type,
            "pca_embedding_dim": self.pca_embedding_dim,
        }, path)
        return path


# ---------------------------------------------------------------------------
# Chunk → subject prediction aggregation
# ---------------------------------------------------------------------------

def aggregate_chunks(
    probs: np.ndarray,
    preds: np.ndarray,
    method: str = "mean_prob",
) -> Tuple[int, float]:
    """
    Combine chunk-level predictions for a single subject.

    Methods
    -------
    mean_prob            mean of chunk PD-probabilities (default)
    majority_vote        majority of hard 0/1 predictions
    confidence_weighted  weight each chunk by |p - 0.5|
    """
    if method == "majority_vote":
        subj_prob = float(np.mean(probs))
        subj_pred = int(np.mean(preds) >= 0.5)
    elif method == "confidence_weighted":
        weights = np.abs(probs - 0.5) + 1e-6
        subj_prob = float(np.average(probs, weights=weights))
        subj_pred = int(subj_prob >= 0.5)
    else:  # mean_prob
        subj_prob = float(np.mean(probs))
        subj_pred = int(subj_prob >= 0.5)
    return subj_pred, subj_prob


# ---------------------------------------------------------------------------
# Leave-One-Subject-Out cross-validation
# ---------------------------------------------------------------------------

def loso_cv(
    features: Dict[str, np.ndarray],
    labels: np.ndarray,
    subject_ids: np.ndarray,
    classifier_type: str = "ensemble_rf_gb_et",
    pca_dim: int = 50,
    aggregation: str = "mean_prob",
    verbose: bool = True,
) -> Dict[str, object]:
    """
    Leave-One-Subject-Out CV: hold out every subject in turn, train on the rest,
    aggregate chunk predictions to a single subject decision, then collect
    subject-level metrics.
    """
    unique_subjects = sorted(set(subject_ids))
    all_true: List[int] = []
    all_preds: List[int] = []
    all_probs: List[float] = []

    for held_out in unique_subjects:
        test_mask = subject_ids == held_out
        train_mask = ~test_mask

        train_feats = {k: v[train_mask] for k, v in features.items()}
        test_feats = {k: v[test_mask] for k, v in features.items()}

        clf = SimpleClassifier(classifier_type, pca_embedding_dim=pca_dim)
        clf.fit(train_feats, labels[train_mask])
        preds = clf.predict(test_feats)
        probs = clf.predict_proba(test_feats)

        subj_pred, subj_prob = aggregate_chunks(probs, preds, aggregation)
        subj_true = int(labels[test_mask][0])

        all_true.append(subj_true)
        all_preds.append(subj_pred)
        all_probs.append(subj_prob)

        if verbose:
            status = "OK" if subj_pred == subj_true else "WRONG"
            print(
                f"  {held_out}: true={'PD' if subj_true else 'HC'} "
                f"pred={'PD' if subj_pred else 'HC'} (p={subj_prob:.2f}) {status}"
            )

    true = np.array(all_true)
    preds = np.array(all_preds)
    probs = np.array(all_probs)

    try:
        auc = roc_auc_score(true, probs)
    except ValueError:
        auc = 0.5

    return {
        "accuracy": accuracy_score(true, preds),
        "balanced_accuracy": balanced_accuracy_score(true, preds),
        "f1_score": f1_score(true, preds, zero_division=0),
        "auc_roc": auc,
        "true_labels": true,
        "predictions": preds,
        "probabilities": probs,
        "subject_ids": list(unique_subjects),
        "n_correct": int((preds == true).sum()),
        "n_total": int(len(true)),
        "confusion_matrix": confusion_matrix(true, preds),
    }
