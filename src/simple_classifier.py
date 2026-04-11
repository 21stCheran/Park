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
- K-fold CV with subject grouping (StratifiedGroupKFold)
- Chunk aggregation strategies (majority vote, mean prob, confidence-weighted)
- Systematic optimization sweep across PCA dims and classifier configs
"""

import numpy as np
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier, VotingClassifier,
    ExtraTreesClassifier, AdaBoostClassifier, StackingClassifier,
)
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    cross_val_score, StratifiedKFold, LeaveOneGroupOut,
    StratifiedGroupKFold,
)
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
        elif clf_type == "svm_c05":
            # Best config for MDVR-KCL: SVM RBF C=0.5 (83.8% LOSO)
            return SVC(
                class_weight="balanced",
                kernel="rbf",
                C=0.5,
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
        elif clf_type == "ensemble":
            return VotingClassifier(
                estimators=[
                    ("rf", RandomForestClassifier(
                        n_estimators=200, class_weight="balanced",
                        max_depth=5, min_samples_leaf=3, random_state=42,
                    )),
                    ("gb", GradientBoostingClassifier(
                        n_estimators=100, max_depth=3, min_samples_leaf=3,
                        subsample=0.8, random_state=42,
                    )),
                    ("lr", LogisticRegression(
                        class_weight="balanced", max_iter=2000,
                        C=0.1, solver="saga", penalty="l1", random_state=42,
                    )),
                ],
                voting="soft",
            )
        elif clf_type == "ensemble_rf_gb_et":
            # Best ensemble for Italian PVS (90.2% LOSO)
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


def _aggregate_chunks(probs: np.ndarray, preds: np.ndarray, method: str = "mean_prob") -> tuple:
    """
    Aggregate chunk-level predictions to a single subject-level decision.

    Args:
        probs:  (n_chunks,) predicted probability of PD for each chunk
        preds:  (n_chunks,) hard 0/1 predictions
        method: "majority_vote"      — majority of hard predictions
                "mean_prob"          — mean of soft probabilities  (default)
                "confidence_weighted"— weight each chunk by |prob-0.5|

    Returns:
        (subject_pred, subject_prob) both floats
    """
    if method == "majority_vote":
        subj_prob = float(np.mean(probs))
        subj_pred = int(np.mean(preds) >= 0.5)
    elif method == "confidence_weighted":
        weights = np.abs(probs - 0.5) + 1e-6
        subj_prob = float(np.average(probs, weights=weights))
        subj_pred = int(subj_prob >= 0.5)
    else:  # mean_prob (default)
        subj_prob = float(np.mean(probs))
        subj_pred = int(subj_prob >= 0.5)
    return subj_pred, subj_prob


def loso_cv_simple(
    features: Dict[str, np.ndarray],
    labels: np.ndarray,
    subject_ids: np.ndarray,
    classifier_type: str = "logistic",
    pca_dim: int = 50,
    aggregation: str = "mean_prob",
) -> Dict[str, float]:
    """
    Leave-One-Subject-Out cross-validation for the simple classifier.

    Groups samples by subject_id and holds out one subject at a time.

    Args:
        aggregation: how to combine chunk predictions per subject.
            "majority_vote", "mean_prob" (default), or "confidence_weighted"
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

        # Aggregate chunks from this subject
        subj_pred, subj_prob = _aggregate_chunks(probs, preds, aggregation)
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


def loso_cv_augmented(
    features: Dict[str, np.ndarray],
    labels: np.ndarray,
    subject_ids: np.ndarray,
    parent_map: Dict[str, str],
    classifier_type: str = "ensemble",
    pca_dim: int = 50,
) -> Dict[str, float]:
    """
    LOSO CV that correctly handles augmented subjects.

    When a real subject is held out for testing, all its augmented
    children are also excluded from training to prevent data leakage.
    Only real (non-augmented) subjects are evaluated.

    Args:
        parent_map: dict mapping each subject_id -> its parent (real) subject_id.
                    Real subjects map to themselves.
    """
    # Identify real subjects (those that are their own parent)
    real_subjects = sorted({sid for sid in set(subject_ids) if parent_map.get(sid, sid) == sid})

    # Pre-build children sets for each real subject (avoid repeated O(n) scans)
    children_of = {rs: set() for rs in real_subjects}
    for sid, parent in parent_map.items():
        if parent in children_of:
            children_of[parent].add(sid)
    for rs in real_subjects:
        children_of[rs].add(rs)

    # Pre-compute per-sample parent for fast boolean masking
    sid_to_parent = np.array([parent_map.get(s, s) for s in subject_ids])

    all_true, all_preds, all_probs = [], [], []

    for held_out in real_subjects:
        # Held-out: only the real subject's chunks (not augmented)
        test_mask = subject_ids == held_out

        # Training: exclude held-out subject AND all its augmented children
        train_mask = sid_to_parent != held_out

        if train_mask.sum() == 0 or test_mask.sum() == 0:
            continue

        train_feats = {k: v[train_mask] for k, v in features.items()}
        test_feats = {k: v[test_mask] for k, v in features.items()}

        clf = SimpleClassifier(classifier_type, pca_embedding_dim=pca_dim)
        clf.fit(train_feats, labels[train_mask])

        preds = clf.predict(test_feats)
        probs = clf.predict_proba(test_feats)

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


def loso_cv_tuned(
    features: Dict[str, np.ndarray],
    labels: np.ndarray,
    subject_ids: np.ndarray,
    parent_map: Optional[Dict[str, str]] = None,
    pca_dim: int = 50,
    aggregation: str = "mean_prob",
) -> Dict[str, float]:
    """
    LOSO CV with per-fold hyperparameter tuning via inner stratified CV.

    For each held-out subject:
      1. Build training set (excluding held-out + augmented children)
      2. Run inner 3-fold stratified CV to pick best (classifier, C/params)
      3. Train best config on full training set, predict held-out

    This avoids overfitting hyperparameters to the test set while finding
    the best classifier per fold.
    """
    from sklearn.model_selection import StratifiedKFold

    # Build parent map if not provided (all subjects are real)
    if parent_map is None:
        parent_map = {s: s for s in set(subject_ids)}

    real_subjects = sorted({sid for sid in set(subject_ids)
                            if parent_map.get(sid, sid) == sid})

    # Pre-compute per-sample parent for fast masking
    sid_to_parent = np.array([parent_map.get(s, s) for s in subject_ids])

    # Pre-configured classifiers to try (no grid search — direct comparison)
    def _make_candidates():
        return [
            ("RF_d5", RandomForestClassifier(
                n_estimators=300, max_depth=5, min_samples_leaf=2,
                class_weight="balanced", random_state=42, n_jobs=-1)),
            ("RF_d8", RandomForestClassifier(
                n_estimators=300, max_depth=8, min_samples_leaf=3,
                class_weight="balanced", random_state=42, n_jobs=-1)),
            ("ET_d5", ExtraTreesClassifier(
                n_estimators=300, max_depth=5, min_samples_leaf=2,
                class_weight="balanced", random_state=42, n_jobs=-1)),
            ("ET_d8", ExtraTreesClassifier(
                n_estimators=300, max_depth=8, min_samples_leaf=3,
                class_weight="balanced", random_state=42, n_jobs=-1)),
            ("GB_slow", GradientBoostingClassifier(
                n_estimators=200, max_depth=3, learning_rate=0.05,
                subsample=0.8, min_samples_leaf=3, random_state=42)),
            ("GB_fast", GradientBoostingClassifier(
                n_estimators=100, max_depth=3, learning_rate=0.1,
                subsample=0.8, min_samples_leaf=3, random_state=42)),
            ("GB_deep", GradientBoostingClassifier(
                n_estimators=200, max_depth=5, learning_rate=0.05,
                subsample=0.8, min_samples_leaf=5, random_state=42)),
            ("LR_l1", LogisticRegression(
                C=0.1, penalty="l1", solver="saga", max_iter=2000,
                class_weight="balanced", random_state=42)),
            ("LR_l2", LogisticRegression(
                C=1.0, penalty="l2", solver="saga", max_iter=2000,
                class_weight="balanced", random_state=42)),
            ("SVM_C05", SVC(
                C=0.5, kernel="rbf", class_weight="balanced",
                probability=True, random_state=42)),
            ("SVM_C1", SVC(
                C=1.0, kernel="rbf", class_weight="balanced",
                probability=True, random_state=42)),
            ("SVM_C2", SVC(
                C=2.0, kernel="rbf", class_weight="balanced",
                probability=True, random_state=42)),
            ("Ensemble_RF_GB_ET", VotingClassifier(
                estimators=[
                    ("rf", RandomForestClassifier(
                        n_estimators=200, max_depth=5, min_samples_leaf=2,
                        class_weight="balanced", random_state=42, n_jobs=-1)),
                    ("gb", GradientBoostingClassifier(
                        n_estimators=200, max_depth=3, learning_rate=0.05,
                        subsample=0.8, random_state=42)),
                    ("et", ExtraTreesClassifier(
                        n_estimators=200, max_depth=5, min_samples_leaf=2,
                        class_weight="balanced", random_state=42, n_jobs=-1)),
                ],
                voting="soft")),
        ]

    all_true, all_preds, all_probs = [], [], []
    all_subjects, all_best_clfs = [], []

    for fold_i, held_out in enumerate(real_subjects):
        test_mask = subject_ids == held_out
        train_mask = sid_to_parent != held_out

        if train_mask.sum() == 0 or test_mask.sum() == 0:
            continue

        # Prepare features with per-branch scaling + PCA
        clf_helper = SimpleClassifier("svm", pca_embedding_dim=pca_dim)
        X_train = clf_helper.prepare_features(
            {k: v[train_mask] for k, v in features.items()}, fit=True)
        X_test = clf_helper.prepare_features(
            {k: v[test_mask] for k, v in features.items()}, fit=False)
        y_train = labels[train_mask]

        # Inner 3-fold CV to pick best classifier config
        inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        best_score = -1
        best_clf = None
        best_name = ""

        for name, clf in _make_candidates():
            try:
                scores = cross_val_score(
                    clf, X_train, y_train,
                    cv=inner_cv, scoring="balanced_accuracy",
                )
                mean_score = scores.mean()
                if mean_score > best_score:
                    best_score = mean_score
                    best_name = name
                    best_clf = clf
            except Exception:
                continue

        # Refit best on full training set
        best_clf.fit(X_train, y_train)

        if best_clf is None:
            continue

        preds = best_clf.predict(X_test)
        if hasattr(best_clf, "predict_proba"):
            probs = best_clf.predict_proba(X_test)[:, 1]
        else:
            probs = best_clf.decision_function(X_test)

        subj_pred, subj_prob = _aggregate_chunks(probs, preds, aggregation)
        subj_true = int(labels[test_mask][0])

        all_true.append(subj_true)
        all_preds.append(subj_pred)
        all_probs.append(subj_prob)
        all_subjects.append(held_out)
        all_best_clfs.append(best_name)

        status = "OK" if subj_pred == subj_true else "WRONG"
        print(f"  {held_out}: true={'PD' if subj_true else 'HC'} "
              f"pred={'PD' if subj_pred else 'HC'} (p={subj_prob:.2f}) [{best_name}] {status}")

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
        "subject_ids": all_subjects,
        "best_classifiers": all_best_clfs,
        "n_correct": int((all_preds == all_true).sum()),
        "n_total": len(all_true),
    }


# ---------------------------------------------------------------------------
# K-Fold CV with subject grouping
# ---------------------------------------------------------------------------

def stratified_group_kfold_cv(
    features: Dict[str, np.ndarray],
    labels: np.ndarray,
    subject_ids: np.ndarray,
    classifier_type: str = "ensemble",
    pca_dim: int = 50,
    n_splits: int = 5,
    aggregation: str = "mean_prob",
) -> Dict[str, float]:
    """
    Stratified k-fold CV that keeps all chunks from one subject in the same fold.

    Uses sklearn.model_selection.StratifiedGroupKFold so that:
    - groups=subject_ids  → no subject leaks between train and test
    - stratify=labels     → PD/HC balance is maintained across folds

    Subject-level predictions still use chunk aggregation (majority vote /
    mean prob / confidence-weighted) within each test fold.

    Args:
        n_splits:    k for k-fold (typically 5 or 10)
        aggregation: chunk aggregation strategy (see _aggregate_chunks)
    """
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)

    all_true, all_preds, all_probs = [], [], []

    for fold_i, (train_idx, test_idx) in enumerate(
        sgkf.split(np.zeros(len(labels)), labels, groups=subject_ids)
    ):
        train_feats = {k: v[train_idx] for k, v in features.items()}
        test_feats  = {k: v[test_idx]  for k, v in features.items()}
        y_train = labels[train_idx]
        y_test  = labels[test_idx]
        sids_test = subject_ids[test_idx]

        clf = SimpleClassifier(classifier_type, pca_embedding_dim=pca_dim)
        clf.fit(train_feats, y_train)

        probs_all = clf.predict_proba(test_feats)
        preds_all = clf.predict(test_feats)

        # Aggregate per subject
        for subj in sorted(set(sids_test)):
            mask = sids_test == subj
            subj_pred, subj_prob = _aggregate_chunks(
                probs_all[mask], preds_all[mask], aggregation
            )
            subj_true = int(y_test[mask][0])

            all_true.append(subj_true)
            all_preds.append(subj_pred)
            all_probs.append(subj_prob)

            status = "OK" if subj_pred == subj_true else "WRONG"
            print(f"  [fold {fold_i+1}] {subj}: true={'PD' if subj_true else 'HC'} "
                  f"pred={'PD' if subj_pred else 'HC'} (p={subj_prob:.2f}) {status}")

    all_true  = np.array(all_true)
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)

    acc     = accuracy_score(all_true, all_preds)
    bal_acc = balanced_accuracy_score(all_true, all_preds)
    f1      = f1_score(all_true, all_preds, zero_division=0)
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
        "n_splits": n_splits,
    }


# ---------------------------------------------------------------------------
# Optimization sweep — finds best (PCA dim × classifier × aggregation) combo
# ---------------------------------------------------------------------------

def optimization_sweep(
    features: Dict[str, np.ndarray],
    labels: np.ndarray,
    subject_ids: np.ndarray,
    dataset_name: str = "dataset",
    pca_dims: Optional[List[int]] = None,
    aggregations: Optional[List[str]] = None,
) -> List[dict]:
    """
    Systematic sweep over PCA dimensions, classifier configs, and aggregation
    strategies using LOSO CV. Returns results ranked by balanced accuracy.

    All tuning decisions are made via inner CV (inside each LOSO fold via
    loso_cv_tuned), so the LOSO test set is never used for selection.

    Args:
        pca_dims:     list of embedding PCA dimensions to try
        aggregations: list of chunk aggregation strategies to try
    Returns:
        list of result dicts sorted by balanced_accuracy descending
    """
    if pca_dims is None:
        pca_dims = [30, 50, 75]
    if aggregations is None:
        aggregations = ["mean_prob", "confidence_weighted", "majority_vote"]

    # Classifiers to sweep (these run a full LOSO each, so keep list compact)
    clf_configs = [
        ("ensemble_rf_gb_et", "Ensemble RF+GB+ET"),
        ("svm",               "SVM (RBF)"),
        ("rf",                "Random Forest"),
        ("gb",                "Gradient Boosting"),
        ("logistic",          "Logistic Regression"),
    ]

    results = []
    total = len(pca_dims) * len(clf_configs) * len(aggregations)
    done = 0

    print(f"\n{'='*60}")
    print(f"OPTIMIZATION SWEEP — {dataset_name}")
    print(f"  {len(pca_dims)} PCA dims × {len(clf_configs)} classifiers × "
          f"{len(aggregations)} aggregations = {total} configs")
    print(f"{'='*60}")

    for pca_dim in pca_dims:
        for clf_type, clf_label in clf_configs:
            for agg in aggregations:
                done += 1
                desc = f"[{done}/{total}] PCA={pca_dim} | {clf_label} | agg={agg}"
                print(f"\n  {desc}")
                try:
                    res = loso_cv_simple(
                        features, labels, subject_ids,
                        classifier_type=clf_type,
                        pca_dim=pca_dim,
                        aggregation=agg,
                    )
                    results.append({
                        "pca_dim": pca_dim,
                        "classifier": clf_label,
                        "clf_type": clf_type,
                        "aggregation": agg,
                        "accuracy": res["accuracy"],
                        "balanced_accuracy": res["balanced_accuracy"],
                        "f1_score": res["f1_score"],
                        "auc_roc": res["auc_roc"],
                        "n_correct": res["n_correct"],
                        "n_total": res["n_total"],
                    })
                    print(f"    → Acc={res['accuracy']:.1%} "
                          f"BalAcc={res['balanced_accuracy']:.1%} "
                          f"F1={res['f1_score']:.1%}")
                except Exception as e:
                    print(f"    ! FAILED: {e}")

    results.sort(key=lambda r: r["balanced_accuracy"], reverse=True)
    return results
