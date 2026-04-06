"""
Simple Classifier for Small Datasets
=====================================
For datasets with <100 samples, neural networks overfit badly.
This module provides sklearn-based classifiers that work better.

Key improvements over naive concatenation:
- Per-branch standardization (prevents 768-dim embeddings from dominating)
- PCA dimensionality reduction on high-dim branches
- Multiple classifier comparison including XGBoost
- LOSO cross-validation support
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, StratifiedKFold, LeaveOneGroupOut
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    roc_auc_score, classification_report, confusion_matrix
)
from typing import Dict, List, Optional
import joblib
from pathlib import Path


class SimpleClassifier:
    """
    Wrapper around sklearn classifiers with per-branch normalization,
    PCA dimensionality reduction, and feature concatenation.
    """

    def __init__(
        self,
        classifier_type: str = "logistic",
        output_dir: Path = None,
        pca_embedding_dim: int = 50,
    ):
        """
        Args:
            classifier_type: One of "logistic", "svm", "rf", "gb", "xgb"
            output_dir: Directory to save model and scaler
            pca_embedding_dim: Reduce embedding dim to this via PCA (0 = no PCA)
        """
        self.classifier_type = classifier_type
        self.output_dir = output_dir or Path("outputs")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.pca_embedding_dim = pca_embedding_dim

        # Per-branch scalers
        self.scalers = {}
        self.pca = None
        self.clf = self._create_classifier(classifier_type)

    def _create_classifier(self, clf_type: str):
        """Create classifier with balanced class weights."""
        if clf_type == "logistic":
            return LogisticRegression(
                class_weight="balanced",
                max_iter=2000,
                C=0.1,
                solver="saga",
                penalty="l1",  # L1 for feature selection with high-dim input
                random_state=42
            )
        elif clf_type == "svm":
            return SVC(
                class_weight="balanced",
                kernel="rbf",
                C=1.0,
                probability=True,
                random_state=42
            )
        elif clf_type == "rf":
            return RandomForestClassifier(
                n_estimators=200,
                class_weight="balanced",
                max_depth=5,
                min_samples_leaf=3,
                random_state=42
            )
        elif clf_type == "gb":
            return GradientBoostingClassifier(
                n_estimators=100,
                max_depth=3,
                min_samples_leaf=3,
                subsample=0.8,
                random_state=42
            )
        elif clf_type == "xgb":
            try:
                from xgboost import XGBClassifier
                return XGBClassifier(
                    n_estimators=100,
                    max_depth=3,
                    learning_rate=0.1,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    use_label_encoder=False,
                    eval_metric="logloss",
                    random_state=42,
                )
            except ImportError:
                print("  XGBoost not installed, falling back to GradientBoosting")
                return self._create_classifier("gb")
        else:
            raise ValueError(f"Unknown classifier type: {clf_type}")

    def prepare_features(
        self,
        features: Dict[str, np.ndarray],
        fit: bool = False,
    ) -> np.ndarray:
        """
        Per-branch standardization + PCA on embeddings, then concatenate.

        This prevents the 768-dim embedding from drowning out the 10-12 dim
        articulatory/glottal features.
        """
        parts = []

        for branch in ["classical", "embedding", "articulatory", "glottal"]:
            data = features[branch]

            if fit:
                scaler = StandardScaler()
                data_scaled = scaler.fit_transform(data)
                self.scalers[branch] = scaler
            else:
                data_scaled = self.scalers[branch].transform(data)

            # Apply PCA to high-dim embedding branch
            if branch == "embedding" and self.pca_embedding_dim > 0:
                if fit:
                    n_components = min(self.pca_embedding_dim, data_scaled.shape[0] - 1, data_scaled.shape[1])
                    self.pca = PCA(n_components=n_components, random_state=42)
                    data_scaled = self.pca.fit_transform(data_scaled)
                else:
                    data_scaled = self.pca.transform(data_scaled)

            parts.append(data_scaled)

        return np.hstack(parts)

    @staticmethod
    def concat_features(features: Dict[str, np.ndarray]) -> np.ndarray:
        """Raw concatenation (for backward compatibility)."""
        return np.hstack([
            features["classical"],
            features["embedding"],
            features["articulatory"],
            features["glottal"]
        ])

    def fit(self, features: Dict[str, np.ndarray], labels: np.ndarray):
        """Fit the classifier with per-branch preprocessing."""
        X = self.prepare_features(features, fit=True)
        self.clf.fit(X, labels)

        # Save model
        joblib.dump({
            "clf": self.clf,
            "scalers": self.scalers,
            "pca": self.pca,
        }, self.output_dir / "classifier.pkl")

        return self

    def predict(self, features: Dict[str, np.ndarray]) -> np.ndarray:
        """Predict class labels."""
        X = self.prepare_features(features, fit=False)
        return self.clf.predict(X)

    def predict_proba(self, features: Dict[str, np.ndarray]) -> np.ndarray:
        """Predict class probabilities."""
        X = self.prepare_features(features, fit=False)

        if hasattr(self.clf, "predict_proba"):
            return self.clf.predict_proba(X)[:, 1]
        else:
            return self.clf.decision_function(X)

    def evaluate(self, features: Dict[str, np.ndarray], labels: np.ndarray) -> Dict:
        """Full evaluation on test set."""
        preds = self.predict(features)
        probs = self.predict_proba(features)

        results = {
            "accuracy": accuracy_score(labels, preds),
            "balanced_accuracy": balanced_accuracy_score(labels, preds),
            "f1_score": f1_score(labels, preds, zero_division=0),
            "predictions": preds,
            "probabilities": probs,
            "confusion_matrix": confusion_matrix(labels, preds),
        }

        try:
            results["auc_roc"] = roc_auc_score(labels, probs)
        except ValueError:
            results["auc_roc"] = 0.5

        results["hc_accuracy"] = (preds[labels == 0] == 0).mean() if (labels == 0).any() else 0
        results["pd_accuracy"] = (preds[labels == 1] == 1).mean() if (labels == 1).any() else 0

        results["report"] = classification_report(
            labels, preds,
            target_names=["Healthy", "PD"],
            output_dict=True,
            zero_division=0,
        )

        return results

    def load(self, model_path: Path = None):
        """Load saved model, scalers, and PCA."""
        model_path = model_path or self.output_dir / "classifier.pkl"
        data = joblib.load(model_path)
        self.clf = data["clf"]
        self.scalers = data["scalers"]
        self.pca = data["pca"]
        return self


def compare_classifiers(
    train_features: Dict[str, np.ndarray],
    train_labels: np.ndarray,
    test_features: Dict[str, np.ndarray],
    test_labels: np.ndarray,
    pca_dim: int = 50,
) -> Dict[str, Dict]:
    """Compare multiple classifiers on the same data."""

    clf_types = ["logistic", "svm", "rf", "gb"]
    try:
        import xgboost
        clf_types.append("xgb")
    except ImportError:
        pass

    results = {}

    for clf_type in clf_types:
        clf = SimpleClassifier(clf_type, pca_embedding_dim=pca_dim)
        clf.fit(train_features, train_labels)
        eval_results = clf.evaluate(test_features, test_labels)
        results[clf_type] = eval_results

        n_hc_test = (test_labels == 0).sum()
        n_pd_test = (test_labels == 1).sum()
        print(f"\n{clf_type.upper()}:")
        print(f"  HC: {int(eval_results['hc_accuracy'] * n_hc_test)}/{n_hc_test} "
              f"| PD: {int(eval_results['pd_accuracy'] * n_pd_test)}/{n_pd_test}")
        print(f"  Accuracy: {eval_results['accuracy']:.2%}")
        print(f"  Balanced Accuracy: {eval_results['balanced_accuracy']:.2%}")
        print(f"  AUC-ROC: {eval_results['auc_roc']:.3f}")

    return results


def loso_cv_simple(
    features: Dict[str, np.ndarray],
    labels: np.ndarray,
    subject_ids: np.ndarray,
    classifier_type: str = "logistic",
    pca_dim: int = 50,
) -> Dict[str, float]:
    """
    Leave-One-Subject-Out cross-validation for the simple classifier.

    Groups samples by subject_id and holds out one subject at a time.
    Uses majority voting across chunks from the same subject.
    """
    unique_subjects = sorted(set(subject_ids))
    all_true = []
    all_preds = []
    all_probs = []

    for held_out in unique_subjects:
        test_mask = subject_ids == held_out
        train_mask = ~test_mask

        train_feats = {k: v[train_mask] for k, v in features.items()}
        test_feats = {k: v[test_mask] for k, v in features.items()}

        clf = SimpleClassifier(classifier_type, pca_embedding_dim=pca_dim)
        clf.fit(train_feats, labels[train_mask])

        preds = clf.predict(test_feats)
        probs = clf.predict_proba(test_feats)

        # Majority vote across chunks from this subject
        subj_pred = int(np.mean(preds) >= 0.5)
        subj_prob = float(np.mean(probs))
        subj_true = int(labels[test_mask][0])

        all_true.append(subj_true)
        all_preds.append(subj_pred)
        all_probs.append(subj_prob)

        status = "OK" if subj_pred == subj_true else "WRONG"
        print(f"  {held_out}: true={'PD' if subj_true else 'HC'} "
              f"pred={'PD' if subj_pred else 'HC'} (p={subj_prob:.2f}) {status}")

    all_true = np.array(all_true)
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)

    acc = accuracy_score(all_true, all_preds)
    bal_acc = balanced_accuracy_score(all_true, all_preds)
    f1 = f1_score(all_true, all_preds, zero_division=0)
    try:
        auc = roc_auc_score(all_true, all_probs)
    except ValueError:
        auc = 0.5

    return {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "f1_score": f1,
        "auc_roc": auc,
        "predictions": all_preds,
        "true_labels": all_true,
        "probabilities": all_probs,
        "n_correct": int((all_preds == all_true).sum()),
        "n_total": len(all_true),
    }


def get_feature_importance(
    features: Dict[str, np.ndarray],
    labels: np.ndarray,
    n_repeats: int = 10,
    classifier_type: str = "svm",
) -> Dict[str, float]:
    """
    Get importance of each feature branch using permutation importance.

    Trains a single classifier on all features, then for each branch,
    randomly shuffles that branch's features across samples and measures
    the accuracy drop on the ORIGINAL model (no retraining).

    This correctly measures each branch's contribution because the trained
    model cannot compensate for the shuffled features.

    Args:
        n_repeats: Number of random shuffles per branch (averaged for stability)
        classifier_type: Which classifier to use for importance measurement
    """
    clf = SimpleClassifier(classifier_type, pca_embedding_dim=50)
    clf.fit(features, labels)
    baseline_acc = clf.evaluate(features, labels)["balanced_accuracy"]

    importances = {}
    rng = np.random.RandomState(42)

    for branch_name in ["classical", "embedding", "articulatory", "glottal"]:
        drops = []
        for _ in range(n_repeats):
            # Shuffle this branch's features across samples (break label association)
            permuted = {k: v.copy() for k, v in features.items()}
            perm_idx = rng.permutation(len(labels))
            permuted[branch_name] = features[branch_name][perm_idx]

            # Evaluate the ORIGINAL model (no retraining)
            permuted_acc = clf.evaluate(permuted, labels)["balanced_accuracy"]
            drops.append(max(0, baseline_acc - permuted_acc))

        importances[branch_name] = float(np.mean(drops))

    # Normalize
    total = sum(importances.values())
    if total > 0:
        importances = {k: v / total for k, v in importances.items()}

    return importances


def get_branch_standalone_accuracy(
    features: Dict[str, np.ndarray],
    labels: np.ndarray,
    subject_ids: np.ndarray,
    classifier_type: str = "svm",
) -> Dict[str, float]:
    """
    Measure each branch's standalone classification accuracy via LOSO-CV.

    This complements permutation importance by showing what each branch
    can achieve on its own, not just how much the combined model needs it.
    """
    results = {}
    for branch_name in ["classical", "embedding", "articulatory", "glottal"]:
        # Create single-branch feature dict with dummy zeros for other branches
        single = {}
        for k in features:
            if k == branch_name:
                single[k] = features[k]
            else:
                single[k] = np.zeros_like(features[k])

        pca_dim = 50 if branch_name == "embedding" else 0
        loso = loso_cv_simple(
            single, labels, subject_ids,
            classifier_type=classifier_type,
            pca_dim=pca_dim,
        )
        results[branch_name] = loso["balanced_accuracy"]

    return results
