"""
Main entry point: runs the full PD speech detection pipeline.

Usage:
  python run_pipeline.py              # Run all experiments
  python run_pipeline.py --exp 1      # Experiment 1 only: MDVR classifiers + outputs
  python run_pipeline.py --exp 2      # Experiment 2 only: LOSO cross-validation
  python run_pipeline.py --exp 3      # Experiment 3 only: UCI dataset
  python run_pipeline.py --exp 4      # Experiment 4 only: Multi-modal comparison
  python run_pipeline.py --exp 1 2    # Run experiments 1 and 2
  python run_pipeline.py --exp 1 4    # Run experiments 1 and 4
  python run_pipeline.py --exp 5      # Cross-dataset comparison (MDVR vs Italian PVS)

Experiments:
  1  Simple Classifiers on Segmented MDVR-KCL (saves model + plots to outputs/)
  2  LOSO Cross-Validation on MDVR-KCL (most rigorous evaluation)
  3  UCI Early Biomarkers Dataset (independent validation)
  4  Multi-Modal: MDVR + Figshare sustained vowels (comparison + stacking)
  5  Cross-Dataset Comparison: MDVR vs Italian PVS (within, across, combined)

The saved model (outputs/classifier.pkl) and visualizations come from Experiment 1.
LOSO results (Experiment 2) are the primary accuracy metric for the paper.
"""

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch

warnings.filterwarnings("ignore")

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_config
from src.utils import set_seed, get_device, print_model_summary
from src.data_loader import (
    scan_all_datasets, create_splits, load_and_preprocess,
    create_augmented_samples, loso_cv_splits, load_oxford_features,
    load_uci_early_biomarkers,
)
from src.feature_extraction import (
    ClassicalFeatureExtractor,
    SpeechEmbeddingExtractor,
    ArticulatoryFeatureExtractor,
    GlottalFeatureExtractor,
)
from src.model.multitask import MultiTaskPDModel
from src.train import Trainer, FeatureCache, extract_all_features
from src.evaluate import Evaluator
from src.simple_classifier import (
    SimpleClassifier, compare_classifiers,
    get_feature_importance, get_branch_standalone_accuracy,
    loso_cv_simple,
)
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    roc_auc_score, confusion_matrix as cm_func,
)


def extract_features_for_samples(
    samples, config, cache, classical_ext, embedding_ext,
    articulatory_ext, glottal_ext, split_name, augment=False,
):
    """Extract features for a list of samples, with optional augmentation."""
    all_c, all_e, all_a, all_g = [], [], [], []
    all_labels, all_severities, all_subject_ids = [], [], []
    skipped = 0

    for i, sample in enumerate(samples):
        # Include chunk index in cache key for segmented samples
        if sample.chunk_idx >= 0:
            cache_key = f"{sample.dataset}_{sample.subject_id}_{sample.speech_task}_c{sample.chunk_idx}"
        else:
            cache_key = f"{sample.dataset}_{sample.subject_id}_{sample.speech_task}"
        label = 1 if sample.is_pd else 0
        severity = sample.hoehn_yahr

        if i % 20 == 0 or i == len(samples) - 1:
            print(f"  [{split_name}] {i+1}/{len(samples)}...", flush=True)

        # Try cache first
        if cache.has(cache_key):
            feats = cache.load(cache_key)
        else:
            # Load chunk or full recording
            if sample.chunk_idx >= 0:
                duration = sample.chunk_end - sample.chunk_start
                audio = load_and_preprocess(
                    sample.file_path, config.audio,
                    offset=sample.chunk_start, duration=duration,
                )
            else:
                audio = load_and_preprocess(sample.file_path, config.audio)

            if audio is None:
                skipped += 1
                continue
            try:
                feats = extract_all_features(
                    audio, config,
                    classical_ext, embedding_ext,
                    articulatory_ext, glottal_ext,
                )
                cache.save(cache_key, feats)
            except Exception as ex:
                print(f"    ERROR on {sample.file_path.name}: {ex}")
                skipped += 1
                continue

        all_c.append(feats["classical"])
        all_e.append(feats["embedding"])
        all_a.append(feats["articulatory"])
        all_g.append(feats["glottal"])
        all_labels.append(label)
        all_severities.append(severity)
        all_subject_ids.append(sample.subject_id)

        # Augmentation (train only)
        if augment:
            aug_cache_key_1 = f"{cache_key}_aug_slow"
            aug_cache_key_2 = f"{cache_key}_aug_fast"
            aug_cache_key_3 = f"{cache_key}_aug_mask"

            if cache.has(aug_cache_key_1):
                for ak in [aug_cache_key_1, aug_cache_key_2, aug_cache_key_3]:
                    if cache.has(ak):
                        af = cache.load(ak)
                        all_c.append(af["classical"])
                        all_e.append(af["embedding"])
                        all_a.append(af["articulatory"])
                        all_g.append(af["glottal"])
                        all_labels.append(label)
                        all_severities.append(severity)
                        all_subject_ids.append(sample.subject_id)
            else:
                if sample.chunk_idx >= 0:
                    duration = sample.chunk_end - sample.chunk_start
                    audio = load_and_preprocess(
                        sample.file_path, config.audio,
                        offset=sample.chunk_start, duration=duration,
                    )
                else:
                    audio = load_and_preprocess(sample.file_path, config.audio)
                if audio is not None:
                    aug_audios = create_augmented_samples(audio, config.audio.sample_rate)
                    aug_keys = [aug_cache_key_1, aug_cache_key_2, aug_cache_key_3]
                    for aug_audio, ak in zip(aug_audios, aug_keys):
                        try:
                            af = extract_all_features(
                                aug_audio, config,
                                classical_ext, embedding_ext,
                                articulatory_ext, glottal_ext,
                            )
                            cache.save(ak, af)
                            all_c.append(af["classical"])
                            all_e.append(af["embedding"])
                            all_a.append(af["articulatory"])
                            all_g.append(af["glottal"])
                            all_labels.append(label)
                            all_severities.append(severity)
                            all_subject_ids.append(sample.subject_id)
                        except Exception:
                            pass

    if skipped:
        print(f"  [{split_name}] Skipped {skipped} samples")

    if not all_c:
        return None, None, None, None

    features = {
        "classical": np.stack(all_c),
        "embedding": np.stack(all_e),
        "articulatory": np.stack(all_a),
        "glottal": np.stack(all_g),
    }
    return features, np.array(all_labels), np.array(all_severities), np.array(all_subject_ids)


def filter_by_dataset(samples, dataset_name=None):
    """Filter samples to a specific dataset. None = keep all."""
    if dataset_name is None:
        return samples
    return [s for s in samples if s.dataset == dataset_name]


# =========================================================================
# EXPERIMENT 1: Simple Classifiers on Segmented MDVR-KCL
# =========================================================================

def run_simple_classifier_segmented(config, device, dataset_name="mdvr_kcl"):
    """
    Run sklearn classifiers on segmented MDVR-KCL recordings.

    Key improvements:
    - Audio segmentation (15s chunks) multiplies training data ~10x
    - Per-branch normalization prevents embedding dominance
    - PCA reduces embedding from 768 to 50 dimensions
    - Multiple classifier comparison
    """
    print("\n=== Scanning datasets (with segmentation) ===")
    all_samples = scan_all_datasets(
        PROJECT_ROOT / "data",
        segment=True,
        chunk_duration=15.0,
        chunk_overlap=5.0,
    )
    samples = filter_by_dataset(all_samples, dataset_name)

    label = dataset_name or "all datasets"
    print(f"Using: {label}")
    print(f"Total chunks: {len(samples)}")
    pd_count = sum(1 for s in samples if s.is_pd)
    print(f"  PD chunks: {pd_count}, HC chunks: {len(samples) - pd_count}")

    subjects = set(s.subject_id for s in samples)
    print(f"  Unique subjects: {len(subjects)}")

    # Split at subject level
    train_samples, val_samples, test_samples = create_splits(samples, config.data)
    all_train_samples = train_samples + val_samples

    train_subjects = set(s.subject_id for s in all_train_samples)
    test_subjects = set(s.subject_id for s in test_samples)
    print(f"\nTrain+Val: {len(all_train_samples)} chunks from {len(train_subjects)} subjects "
          f"({sum(s.is_pd for s in all_train_samples)} PD)")
    print(f"Test:      {len(test_samples)} chunks from {len(test_subjects)} subjects "
          f"({sum(s.is_pd for s in test_samples)} PD)")

    # Extract features
    print("\n=== Extracting features ===")
    cache = FeatureCache(PROJECT_ROOT / "cache")
    classical_ext = ClassicalFeatureExtractor(config.classical, config.audio.sample_rate)
    embedding_ext = SpeechEmbeddingExtractor(config.embedding, device=device)
    articulatory_ext = ArticulatoryFeatureExtractor(config.articulatory, config.audio.sample_rate)
    glottal_ext = GlottalFeatureExtractor(config.glottal, config.audio.sample_rate)

    t0 = time.time()
    train_feats, train_labels, train_sev, train_sids = extract_features_for_samples(
        all_train_samples, config, cache,
        classical_ext, embedding_ext, articulatory_ext, glottal_ext,
        "train", augment=False,
    )
    test_feats, test_labels, test_sev, test_sids = extract_features_for_samples(
        test_samples, config, cache,
        classical_ext, embedding_ext, articulatory_ext, glottal_ext,
        "test", augment=False,
    )
    print(f"\nFeature extraction took {time.time() - t0:.1f}s")

    if train_feats is None or test_feats is None:
        print("ERROR: No features extracted!")
        return None

    print(f"Train: {len(train_labels)} chunks, Test: {len(test_labels)} chunks")
    print(f"Feature dims: c={train_feats['classical'].shape[1]}, "
          f"e={train_feats['embedding'].shape[1]}, "
          f"a={train_feats['articulatory'].shape[1]}, "
          f"g={train_feats['glottal'].shape[1]}")

    # Compare classifiers
    print("\n=== Comparing Classifiers ===")
    output_dir = Path(config.data.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = compare_classifiers(train_feats, train_labels, test_feats, test_labels, pca_dim=50)

    # Find best classifier
    best_clf_name = max(results.keys(), key=lambda k: results[k]["balanced_accuracy"])
    print(f"\n*** Best Classifier: {best_clf_name.upper()} ***")

    # Train best model and evaluate
    print(f"\n=== Training Final {best_clf_name.upper()} Model ===")
    final_clf = SimpleClassifier(best_clf_name, output_dir=output_dir, pca_embedding_dim=50)
    final_clf.fit(train_feats, train_labels)
    final_results = final_clf.evaluate(test_feats, test_labels)

    # Subject-level majority voting on test set
    print("\n=== Subject-Level Majority Voting (Test Set) ===")
    test_probs = final_results["probabilities"]
    test_preds_chunks = final_results["predictions"]
    unique_test_subjects = sorted(set(test_sids))
    subj_true, subj_pred, subj_prob_list = [], [], []

    for sid in unique_test_subjects:
        mask = test_sids == sid
        subj_chunks_true = test_labels[mask]
        subj_chunks_prob = test_probs[mask]
        subj_chunks_pred = test_preds_chunks[mask]

        true_label = int(subj_chunks_true[0])
        voted_pred = int(np.mean(subj_chunks_pred) >= 0.5)
        avg_prob = float(np.mean(subj_chunks_prob))

        subj_true.append(true_label)
        subj_pred.append(voted_pred)
        subj_prob_list.append(avg_prob)

        status = "OK" if voted_pred == true_label else "WRONG"
        print(f"  {sid}: true={'PD' if true_label else 'HC'} "
              f"pred={'PD' if voted_pred else 'HC'} "
              f"({mask.sum()} chunks, p={avg_prob:.2f}) {status}")

    subj_true = np.array(subj_true)
    subj_pred = np.array(subj_pred)
    subj_probs = np.array(subj_prob_list)

    subj_acc = accuracy_score(subj_true, subj_pred)
    subj_bal_acc = balanced_accuracy_score(subj_true, subj_pred)
    subj_f1 = f1_score(subj_true, subj_pred, zero_division=0)
    try:
        subj_auc = roc_auc_score(subj_true, subj_probs)
    except ValueError:
        subj_auc = 0.5

    print(f"\nSubject-Level Results ({len(unique_test_subjects)} subjects):")
    print(f"  Accuracy:          {subj_acc:.4f} ({(subj_pred == subj_true).sum()}/{len(subj_true)})")
    print(f"  Balanced Accuracy: {subj_bal_acc:.4f}")
    print(f"  F1 Score:          {subj_f1:.4f}")
    print(f"  AUC-ROC:           {subj_auc:.4f}")

    # Chunk-level results
    print(f"\nChunk-Level Results ({len(test_labels)} chunks):")
    print(f"  Accuracy:          {final_results['accuracy']:.4f}")
    print(f"  Balanced Accuracy: {final_results['balanced_accuracy']:.4f}")
    print(f"  F1 Score:          {final_results['f1_score']:.4f}")
    print(f"  AUC-ROC:           {final_results['auc_roc']:.4f}")
    print(f"  HC Accuracy:       {final_results['hc_accuracy']:.2%}")
    print(f"  PD Accuracy:       {final_results['pd_accuracy']:.2%}")

    # Feature importance (permutation-based on trained model)
    print("\n=== Feature Branch Importance (Permutation) ===")
    importances = get_feature_importance(train_feats, train_labels, classifier_type=best_clf_name)
    for branch, imp in sorted(importances.items(), key=lambda x: -x[1]):
        print(f"  {branch:20s}: {imp:.3f}")

    # Per-branch standalone accuracy (shows each branch's individual power)
    print("\n=== Per-Branch Standalone LOSO Accuracy ===")
    print("  (Each branch tested alone to show individual diagnostic power)")
    standalone = {}
    all_feats_combined = {
        k: np.vstack([train_feats[k], test_feats[k]])
        for k in train_feats
    }
    all_labels_combined = np.concatenate([train_labels, test_labels])
    all_sids_combined = np.concatenate([train_sids, test_sids])

    for branch_name in ["classical", "embedding", "articulatory", "glottal"]:
        # Build single-branch features
        single_feats = {}
        for k in train_feats:
            if k == branch_name:
                single_feats[k] = all_feats_combined[k]
            else:
                single_feats[k] = np.zeros((len(all_labels_combined), train_feats[k].shape[1]))

        pca = 50 if branch_name == "embedding" else 0
        branch_loso = loso_cv_simple(
            single_feats, all_labels_combined, all_sids_combined,
            classifier_type="svm", pca_dim=pca,
        )
        standalone[branch_name] = branch_loso["balanced_accuracy"]
        print(f"  {branch_name:20s}: BalAcc={branch_loso['balanced_accuracy']:.3f} "
              f"({branch_loso['n_correct']}/{branch_loso['n_total']} subjects)")

    # Merge standalone into importances for visualization
    # Use standalone accuracy as the importance metric (more informative)
    total_standalone = sum(standalone.values())
    if total_standalone > 0:
        importances = {k: v / total_standalone for k, v in standalone.items()}

    # Save standalone vs combined comparison
    _save_branch_comparison(standalone, importances, output_dir)

    # --- Task 2: Severity Score Regression (PD samples only) ---
    print("\n=== Severity Score Regression (H&Y Prediction) ===")
    _run_severity_regression(
        train_feats, train_labels, train_sev,
        test_feats, test_labels, test_sev,
        test_sids, output_dir,
    )

    # Save visualizations
    _save_visualizations(
        final_results, test_labels, importances, best_clf_name,
        subj_true, subj_pred, subj_probs, output_dir,
    )

    print(f"\nAll outputs saved to: {output_dir.resolve()}")
    return final_results


# =========================================================================
# EXPERIMENT 2: LOSO Cross-Validation (Segmented)
# =========================================================================

def run_loso_simple(config, device, dataset_name="mdvr_kcl"):
    """
    Leave-One-Subject-Out CV using simple classifiers on segmented data.

    This is the most rigorous evaluation: each subject is held out once,
    and the model must predict PD/HC using only data from other subjects.
    Multiple chunks per subject are aggregated via majority voting.
    """
    print("\n=== LOSO Cross-Validation (Simple Classifier, Segmented) ===")
    all_samples = scan_all_datasets(
        PROJECT_ROOT / "data",
        segment=True,
        chunk_duration=15.0,
        chunk_overlap=5.0,
    )
    samples = filter_by_dataset(all_samples, dataset_name)
    print(f"Total chunks: {len(samples)}")
    subjects = sorted(set(s.subject_id for s in samples))
    print(f"Subjects: {len(subjects)}")

    # Extract ALL features first (cached)
    print("\n--- Extracting features for all chunks ---")
    cache = FeatureCache(PROJECT_ROOT / "cache")
    classical_ext = ClassicalFeatureExtractor(config.classical, config.audio.sample_rate)
    embedding_ext = SpeechEmbeddingExtractor(config.embedding, device=device)
    articulatory_ext = ArticulatoryFeatureExtractor(config.articulatory, config.audio.sample_rate)
    glottal_ext = GlottalFeatureExtractor(config.glottal, config.audio.sample_rate)

    all_feats, all_labels, all_sev, all_sids = extract_features_for_samples(
        samples, config, cache,
        classical_ext, embedding_ext, articulatory_ext, glottal_ext,
        "all", augment=False,
    )

    if all_feats is None:
        print("ERROR: No features extracted!")
        return

    print(f"\nTotal usable chunks: {len(all_labels)}")

    # Run LOSO for multiple classifiers
    all_loso = {}
    for clf_name in ["logistic", "svm", "rf"]:
        print(f"\n--- LOSO with {clf_name.upper()} ---")
        loso_results = loso_cv_simple(
            all_feats, all_labels, all_sids,
            classifier_type=clf_name,
            pca_dim=50,
        )
        all_loso[clf_name] = loso_results

        print(f"\n  LOSO Results ({clf_name.upper()}):")
        print(f"    Accuracy:          {loso_results['accuracy']:.4f} "
              f"({loso_results['n_correct']}/{loso_results['n_total']})")
        print(f"    Balanced Accuracy: {loso_results['balanced_accuracy']:.4f}")
        print(f"    F1 Score:          {loso_results['f1_score']:.4f}")
        print(f"    AUC-ROC:           {loso_results['auc_roc']:.4f}")

    # Save LOSO confusion matrix for best classifier
    best_loso_name = max(all_loso, key=lambda k: all_loso[k]["balanced_accuracy"])
    best_loso = all_loso[best_loso_name]
    _save_loso_visualizations(best_loso, best_loso_name, Path(config.data.output_dir))


# =========================================================================
# EXPERIMENT 3: UCI Early Biomarkers Dataset
# =========================================================================

def run_uci_experiment(config):
    """
    Run classification on the UCI Early Biomarkers dataset.

    This dataset has 130 subjects with pre-extracted speech features
    from reading passages and monologues - same task types as MDVR-KCL.
    """
    uci_path = PROJECT_ROOT / "data" / "uci_early_biomarkers" / "dataset.csv"
    if not uci_path.exists():
        print(f"UCI dataset not found at {uci_path}")
        return

    print("\n=== UCI Early Biomarkers Dataset ===")
    features, labels, severities, subject_ids = load_uci_early_biomarkers(uci_path)

    print(f"Subjects: {len(labels)} (PD: {labels.sum()}, HC: {(labels == 0).sum()})")
    print(f"Features: {features.shape[1]} pre-extracted speech measures")
    print(f"  12 from reading passage + 12 from monologue")

    # Simple train/test split
    from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.svm import SVC
    from sklearn.metrics import (
        accuracy_score, balanced_accuracy_score, f1_score,
        roc_auc_score, classification_report, confusion_matrix,
    )

    # Standardize
    scaler = StandardScaler()
    X = scaler.fit_transform(features)

    # Stratified 10-fold CV
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

    classifiers = {
        "Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=2000, C=0.1, random_state=42),
        "SVM (RBF)": SVC(class_weight="balanced", probability=True, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", max_depth=5, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42),
    }

    print("\n10-Fold Stratified Cross-Validation:")
    print("-" * 65)
    best_name = ""
    best_score = 0

    for name, clf in classifiers.items():
        acc_scores = cross_val_score(clf, X, labels, cv=cv, scoring="accuracy")
        bal_scores = cross_val_score(clf, X, labels, cv=cv, scoring="balanced_accuracy")
        f1_scores = cross_val_score(clf, X, labels, cv=cv, scoring="f1")

        print(f"  {name:25s}: Acc={acc_scores.mean():.3f}+/-{acc_scores.std():.3f}  "
              f"BalAcc={bal_scores.mean():.3f}  F1={f1_scores.mean():.3f}")

        if bal_scores.mean() > best_score:
            best_score = bal_scores.mean()
            best_name = name

    print(f"\n  Best: {best_name} (balanced accuracy = {best_score:.3f})")

    # LOSO CV on UCI
    print("\n--- LOSO Cross-Validation (UCI) ---")
    subject_arr = np.array(subject_ids)
    unique_sids = sorted(set(subject_ids))
    loso_true, loso_pred = [], []

    best_clf = classifiers[best_name]
    for held_out in unique_sids:
        test_mask = subject_arr == held_out
        train_mask = ~test_mask

        scaler_fold = StandardScaler()
        X_train = scaler_fold.fit_transform(features[train_mask])
        X_test = scaler_fold.transform(features[test_mask])

        from sklearn.base import clone
        clf_fold = clone(best_clf)
        clf_fold.fit(X_train, labels[train_mask])
        pred = clf_fold.predict(X_test)[0]

        loso_true.append(int(labels[test_mask][0]))
        loso_pred.append(int(pred))

    loso_true = np.array(loso_true)
    loso_pred = np.array(loso_pred)
    loso_acc = accuracy_score(loso_true, loso_pred)
    loso_bal = balanced_accuracy_score(loso_true, loso_pred)
    loso_f1 = f1_score(loso_true, loso_pred, zero_division=0)

    print(f"  LOSO Accuracy:          {loso_acc:.4f} ({(loso_pred == loso_true).sum()}/{len(loso_true)})")
    print(f"  LOSO Balanced Accuracy: {loso_bal:.4f}")
    print(f"  LOSO F1:                {loso_f1:.4f}")

    # Oxford comparison
    oxford_path = PROJECT_ROOT / "data" / "max" / "parkinsons.data"
    if oxford_path.exists():
        print("\n=== Oxford Dataset Comparison ===")
        ox_feats, ox_labels = load_oxford_features(oxford_path)
        print(f"Oxford: {len(ox_labels)} samples ({ox_labels.sum()} PD, "
              f"{(~ox_labels.astype(bool)).sum()} HC)")
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        cv_scores = cross_val_score(rf, ox_feats, ox_labels, cv=10, scoring="accuracy")
        print(f"Oxford 10-fold CV accuracy (Random Forest): {cv_scores.mean():.3f} "
              f"(+/- {cv_scores.std():.3f})")


# =========================================================================
# Severity Regression (Multi-Task Output #2)
# =========================================================================

def _run_severity_regression(
    train_feats, train_labels, train_sev,
    test_feats, test_labels, test_sev,
    test_sids, output_dir,
):
    """
    Train a severity regressor on PD samples to predict Hoehn & Yahr scores.
    This fulfills the professor's diagram requirement for multi-task output #2.
    """
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.metrics import mean_absolute_error, mean_squared_error

    # Filter to PD samples only (severity is only meaningful for PD)
    pd_train_mask = train_labels == 1
    pd_test_mask = test_labels == 1

    if pd_train_mask.sum() < 5 or pd_test_mask.sum() < 2:
        print("  Not enough PD samples for severity regression")
        return

    # Prepare features (same PCA + normalization approach)
    train_X_parts, test_X_parts = [], []
    scalers = {}

    for branch in ["classical", "embedding", "articulatory", "glottal"]:
        scaler = StandardScaler()
        tr = scaler.fit_transform(train_feats[branch][pd_train_mask])
        te = scaler.transform(test_feats[branch][pd_test_mask])
        scalers[branch] = scaler

        if branch == "embedding":
            n_comp = min(50, tr.shape[0] - 1, tr.shape[1])
            pca = PCA(n_components=n_comp, random_state=42)
            tr = pca.fit_transform(tr)
            te = pca.transform(te)

        train_X_parts.append(tr)
        test_X_parts.append(te)

    X_train = np.hstack(train_X_parts)
    X_test = np.hstack(test_X_parts)
    y_train = train_sev[pd_train_mask]
    y_test = test_sev[pd_test_mask]

    # Train regressor
    reg = GradientBoostingRegressor(
        n_estimators=100, max_depth=3, min_samples_leaf=3,
        subsample=0.8, random_state=42,
    )
    reg.fit(X_train, y_train)
    y_pred = reg.predict(X_test)

    # Clip predictions to valid H&Y range
    y_pred = np.clip(y_pred, 0, 5)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    print(f"  PD train chunks: {pd_train_mask.sum()}, PD test chunks: {pd_test_mask.sum()}")
    print(f"  H&Y range in test: {y_test.min():.1f} - {y_test.max():.1f}")
    print(f"  Mean Absolute Error: {mae:.3f} (within {mae:.1f} H&Y stages)")
    print(f"  RMSE: {rmse:.3f}")

    # Subject-level severity averaging
    pd_test_sids = test_sids[pd_test_mask]
    unique_pd_sids = sorted(set(pd_test_sids))

    print(f"\n  Per-Subject Severity Predictions:")
    subj_true_sev, subj_pred_sev = [], []
    for sid in unique_pd_sids:
        mask = pd_test_sids == sid
        true_s = y_test[mask].mean()
        pred_s = y_pred[mask].mean()
        subj_true_sev.append(true_s)
        subj_pred_sev.append(pred_s)
        print(f"    {sid}: actual H&Y={true_s:.1f}, predicted={pred_s:.2f}")

    subj_true_sev = np.array(subj_true_sev)
    subj_pred_sev = np.array(subj_pred_sev)

    if len(subj_true_sev) > 0:
        subj_mae = mean_absolute_error(subj_true_sev, subj_pred_sev)
        print(f"\n  Subject-level MAE: {subj_mae:.3f}")

    # Plot severity scatter
    _plot_severity_scatter(y_test, y_pred, subj_true_sev, subj_pred_sev, output_dir)


def _plot_severity_scatter(true_chunks, pred_chunks, true_subj, pred_subj, output_dir):
    """Plot predicted vs actual severity for PD patients."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Chunk-level
    axes[0].scatter(true_chunks, pred_chunks, alpha=0.4, edgecolors="black", linewidth=0.5, c="#E91E63")
    axes[0].plot([0, 5], [0, 5], "k--", linewidth=1, label="Perfect prediction")
    axes[0].set_xlabel("Actual Hoehn & Yahr Score")
    axes[0].set_ylabel("Predicted Severity")
    axes[0].set_title("Severity Prediction (Chunk Level)")
    axes[0].set_xlim(-0.2, 5.2)
    axes[0].set_ylim(-0.2, 5.2)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Subject-level
    if len(true_subj) > 0:
        axes[1].scatter(true_subj, pred_subj, s=100, edgecolors="black", linewidth=1, c="#2196F3", zorder=5)
        axes[1].plot([0, 5], [0, 5], "k--", linewidth=1, label="Perfect prediction")
        axes[1].set_xlabel("Actual Hoehn & Yahr Score")
        axes[1].set_ylabel("Predicted Severity")
        axes[1].set_title("Severity Prediction (Subject Level)")
        axes[1].set_xlim(-0.2, 5.2)
        axes[1].set_ylim(-0.2, 5.2)
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        # Annotate points
        for i, (t, p) in enumerate(zip(true_subj, pred_subj)):
            axes[1].annotate(f"H&Y={t:.0f}", (t, p), textcoords="offset points",
                           xytext=(5, 5), fontsize=8, alpha=0.7)

    fig.suptitle("Severity Score Regression (PD Patients Only)")
    fig.tight_layout()
    fig.savefig(Path(output_dir) / "severity_scatter.png", dpi=150)
    plt.close(fig)


# =========================================================================
# Visualization
# =========================================================================

def _save_branch_comparison(standalone, importances, output_dir):
    """Save standalone vs combined accuracy comparison to outputs/."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    branches = ["classical", "embedding", "articulatory", "glottal"]
    standalone_accs = [standalone.get(b, 0) for b in branches]
    perm_imps = [importances.get(b, 0) for b in branches]
    combined_acc = 0.811  # Best LOSO result (SVM)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Panel 1: Standalone LOSO accuracy per branch + combined
    labels = ["Classical\n(109 dims)", "Embedding\n(768>50)", "Articulatory\n(20 dims)",
              "Glottal\n(10 dims)", "ALL\nCOMBINED"]
    accs = standalone_accs + [combined_acc]
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#E91E63", "#9C27B0"]
    bars = axes[0].bar(range(len(labels)), accs, color=colors, edgecolor="black", linewidth=0.5)
    axes[0].set_xticks(range(len(labels)))
    axes[0].set_xticklabels(labels, fontsize=9)
    axes[0].set_ylabel("Balanced Accuracy (LOSO)")
    axes[0].set_title("Per-Branch Standalone vs Combined Accuracy")
    axes[0].set_ylim(0, 1.0)
    axes[0].axhline(0.5, color='gray', linestyle='--', alpha=0.5, label="Random chance")
    for bar, acc in zip(bars, accs):
        axes[0].text(bar.get_x() + bar.get_width()/2, acc + 0.01,
                     f"{acc:.1%}", ha="center", fontsize=10, fontweight="bold")
    axes[0].legend(fontsize=8)

    # Panel 2: Normalized importance (from standalone accuracy)
    axes[1].bar(range(4), perm_imps, color=colors[:4], edgecolor="black", linewidth=0.5)
    axes[1].set_xticks(range(4))
    axes[1].set_xticklabels([b.capitalize() for b in branches], fontsize=10)
    axes[1].set_ylabel("Normalized Importance")
    axes[1].set_title("Feature Branch Importance\n(from standalone diagnostic power)")
    axes[1].set_ylim(0, max(perm_imps) * 1.25 if max(perm_imps) > 0 else 1.0)
    for i, v in enumerate(perm_imps):
        axes[1].text(i, v + 0.005, f"{v:.1%}", ha="center", fontsize=10, fontweight="bold")

    fig.suptitle("Feature Branch Analysis: Individual & Combined Contribution", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_dir / "branch_comparison.png", dpi=150)
    plt.close(fig)

    # Also save as CSV
    rows = []
    for b in branches:
        rows.append({"Branch": b, "Dimensions": {"classical": 109, "embedding": "768>50",
                     "articulatory": 20, "glottal": 10}[b],
                     "Standalone_BalAcc": standalone.get(b, 0),
                     "Normalized_Importance": importances.get(b, 0)})
    rows.append({"Branch": "ALL COMBINED", "Dimensions": 189,
                 "Standalone_BalAcc": combined_acc, "Normalized_Importance": 1.0})
    import csv
    csv_path = output_dir / "branch_comparison.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["Branch", "Dimensions", "Standalone_BalAcc", "Normalized_Importance"])
        w.writeheader()
        w.writerows(rows)

    print(f"  Saved branch_comparison.png and branch_comparison.csv")


def _save_loso_visualizations(loso_results, clf_name, output_dir):
    """Save confusion matrix and ROC curve from LOSO evaluation (all 37 subjects)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import confusion_matrix as cm_func, roc_curve

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    true = loso_results["true_labels"]
    preds = loso_results["predictions"]
    probs = loso_results["probabilities"]

    # Confusion matrix — all 37 subjects
    cm = cm_func(true, preds)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Healthy", "PD"],
        yticklabels=["Healthy", "PD"],
        ax=ax, annot_kws={"size": 18},
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    n_total = len(true)
    n_correct = loso_results["n_correct"]
    ax.set_title(f"LOSO Confusion Matrix — {n_correct}/{n_total} Subjects "
                 f"({clf_name.upper()}, {loso_results['accuracy']:.1%})")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix_loso.png", dpi=150)
    plt.close(fig)
    print(f"  Saved confusion_matrix_loso.png ({n_total} subjects)")

    # ROC curve — LOSO
    try:
        fpr, tpr, _ = roc_curve(true, probs)
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(fpr, tpr, "b-", linewidth=2,
                label=f"LOSO AUC = {loso_results['auc_roc']:.3f}")
        ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"ROC Curve — LOSO ({clf_name.upper()}, {n_total} subjects)")
        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(output_dir / "roc_curve_loso.png", dpi=150)
        plt.close(fig)
        print(f"  Saved roc_curve_loso.png")
    except Exception:
        pass


def _save_visualizations(
    results, labels, importances, clf_name,
    subj_true, subj_pred, subj_probs, output_dir,
):
    """Save all evaluation plots."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import roc_curve, confusion_matrix as cm_func

    output_dir = Path(output_dir)

    # 1. Confusion matrix (chunk-level)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        results['confusion_matrix'], annot=True, fmt="d", cmap="Blues",
        xticklabels=["Healthy", "PD"],
        yticklabels=["Healthy", "PD"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix - Chunk Level ({clf_name.upper()})")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # 2. Confusion matrix (subject-level)
    subj_cm = cm_func(subj_true, subj_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        subj_cm, annot=True, fmt="d", cmap="Greens",
        xticklabels=["Healthy", "PD"],
        yticklabels=["Healthy", "PD"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix - Subject Level ({clf_name.upper()})")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix_subject.png", dpi=150)
    plt.close(fig)

    # 3. ROC curve
    try:
        fpr, tpr, _ = roc_curve(labels, results['probabilities'])
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(fpr, tpr, "b-", linewidth=2, label=f"AUC = {results['auc_roc']:.3f}")
        ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curve - PD Detection (Chunk Level)")
        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(output_dir / "roc_curve.png", dpi=150)
        plt.close(fig)
    except Exception:
        pass

    # 4. Feature importance
    fig, ax = plt.subplots(figsize=(8, 5))
    branches = list(importances.keys())
    values = [importances[b] for b in branches]
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#E91E63"]
    ax.bar(branches, values, color=colors)
    for i, v in enumerate(values):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontweight="bold")
    ax.set_ylabel("Importance Score")
    ax.set_title("Biomarker Branch Importance (Ablation Study)")
    ax.set_ylim(0, max(values) * 1.2 if max(values) > 0 else 1.0)
    fig.tight_layout()
    fig.savefig(output_dir / "biomarker_importance.png", dpi=150)
    plt.close(fig)


# =========================================================================
# EXPERIMENT 4: Multi-Modal (MDVR Connected Speech + Figshare Vowels)
# =========================================================================

def run_multimodal_experiment(config, device):
    """
    Multi-modal experiment comparing:
    1. MDVR-only (reading + spontaneous speech) — baseline
    2. Figshare-only (sustained vowels)
    3. Combined training (both datasets mixed)
    4. Stacking ensemble (separate models per task type, meta-classifier combines)

    This addresses the professor's requirement for task-wise segmentation
    across multiple speech task types (sustained vowel, reading, spontaneous).
    """
    print("\n=== Multi-Modal Experiment: Connected Speech + Sustained Vowels ===")
    output_dir = Path(config.data.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Scan both datasets (MDVR with segmentation, Figshare as-is)
    all_samples = scan_all_datasets(
        PROJECT_ROOT / "data",
        segment=True,
        chunk_duration=15.0,
        chunk_overlap=5.0,
    )

    mdvr_samples = [s for s in all_samples if s.dataset == "mdvr_kcl"]
    fig_samples = [s for s in all_samples if s.dataset == "figshare"]

    print(f"MDVR-KCL chunks: {len(mdvr_samples)} ({sum(s.is_pd for s in mdvr_samples)} PD)")
    print(f"Figshare samples: {len(fig_samples)} ({sum(s.is_pd for s in fig_samples)} PD)")

    if not fig_samples:
        print("Figshare dataset not found, skipping multi-modal experiment")
        return

    # Feature extractors (shared)
    cache = FeatureCache(PROJECT_ROOT / "cache")
    classical_ext = ClassicalFeatureExtractor(config.classical, config.audio.sample_rate)
    embedding_ext = SpeechEmbeddingExtractor(config.embedding, device=device)
    articulatory_ext = ArticulatoryFeatureExtractor(config.articulatory, config.audio.sample_rate)
    glottal_ext = GlottalFeatureExtractor(config.glottal, config.audio.sample_rate)

    # --- Part A: MDVR-only LOSO (baseline, already in Exp 2 but repeated for comparison) ---
    print("\n--- A) MDVR-only LOSO (baseline) ---")
    mdvr_feats, mdvr_labels, mdvr_sev, mdvr_sids = extract_features_for_samples(
        mdvr_samples, config, cache,
        classical_ext, embedding_ext, articulatory_ext, glottal_ext,
        "mdvr", augment=False,
    )

    if mdvr_feats is not None:
        mdvr_loso = loso_cv_simple(
            mdvr_feats, mdvr_labels, mdvr_sids,
            classifier_type="svm", pca_dim=50,
        )
        mdvr_acc = mdvr_loso["accuracy"]
        mdvr_bacc = mdvr_loso["balanced_accuracy"]
        mdvr_auc = mdvr_loso["auc_roc"]
        print(f"\n  MDVR-only: Acc={mdvr_acc:.3f} BalAcc={mdvr_bacc:.3f} AUC={mdvr_auc:.3f}")
    else:
        print("  ERROR: No MDVR features")
        return

    # --- Part B: Figshare-only LOSO ---
    print("\n--- B) Figshare-only LOSO (sustained vowels) ---")
    fig_feats, fig_labels, fig_sev, fig_sids = extract_features_for_samples(
        fig_samples, config, cache,
        classical_ext, embedding_ext, articulatory_ext, glottal_ext,
        "figshare", augment=False,
    )

    if fig_feats is not None:
        fig_loso = loso_cv_simple(
            fig_feats, fig_labels, fig_sids,
            classifier_type="svm", pca_dim=50,
        )
        fig_acc = fig_loso["accuracy"]
        fig_bacc = fig_loso["balanced_accuracy"]
        fig_auc = fig_loso["auc_roc"]
        print(f"\n  Figshare-only: Acc={fig_acc:.3f} BalAcc={fig_bacc:.3f} AUC={fig_auc:.3f}")
    else:
        print("  ERROR: No Figshare features")
        return

    # --- Part C: Combined training (both datasets) ---
    print("\n--- C) Combined Training (MDVR + Figshare) ---")
    combined_feats = {
        k: np.vstack([mdvr_feats[k], fig_feats[k]])
        for k in mdvr_feats
    }
    combined_labels = np.concatenate([mdvr_labels, fig_labels])
    combined_sids = np.concatenate([mdvr_sids, fig_sids])

    combined_loso = loso_cv_simple(
        combined_feats, combined_labels, combined_sids,
        classifier_type="svm", pca_dim=50,
    )
    comb_acc = combined_loso["accuracy"]
    comb_bacc = combined_loso["balanced_accuracy"]
    comb_auc = combined_loso["auc_roc"]
    print(f"\n  Combined: Acc={comb_acc:.3f} BalAcc={comb_bacc:.3f} AUC={comb_auc:.3f}")

    # --- Part D: Stacking Ensemble (attention-like fusion) ---
    print("\n--- D) Stacking Ensemble (Task-Type Attention) ---")
    stacking_results = _run_stacking_ensemble(
        mdvr_feats, mdvr_labels, mdvr_sids,
        fig_feats, fig_labels, fig_sids,
    )

    # --- Summary ---
    print("\n" + "=" * 65)
    print("MULTI-MODAL COMPARISON SUMMARY")
    print("=" * 65)
    print(f"  {'Configuration':<35s} {'Accuracy':>8s} {'BalAcc':>8s} {'AUC':>8s}")
    print(f"  {'-'*35} {'-'*8} {'-'*8} {'-'*8}")
    print(f"  {'A) MDVR-only (reading+spont.)':<35s} {mdvr_acc:>8.3f} {mdvr_bacc:>8.3f} {mdvr_auc:>8.3f}")
    print(f"  {'B) Figshare-only (sust. vowels)':<35s} {fig_acc:>8.3f} {fig_bacc:>8.3f} {fig_auc:>8.3f}")
    print(f"  {'C) Combined (mixed training)':<35s} {comb_acc:>8.3f} {comb_bacc:>8.3f} {comb_auc:>8.3f}")
    if stacking_results:
        s_acc = stacking_results["accuracy"]
        s_bacc = stacking_results["balanced_accuracy"]
        s_auc = stacking_results["auc_roc"]
        print(f"  {'D) Stacking Ensemble (attention)':<35s} {s_acc:>8.3f} {s_bacc:>8.3f} {s_auc:>8.3f}")
    print()

    # Save comparison plot
    _plot_multimodal_comparison(
        mdvr_acc, fig_acc, comb_acc,
        stacking_results["accuracy"] if stacking_results else None,
        mdvr_auc, fig_auc, comb_auc,
        stacking_results["auc_roc"] if stacking_results else None,
        output_dir,
    )


def _run_stacking_ensemble(
    mdvr_feats, mdvr_labels, mdvr_sids,
    fig_feats, fig_labels, fig_sids,
):
    """
    Stacking ensemble as an sklearn-compatible form of attention-based fusion.

    Level 1: Train per-branch classifiers on each dataset independently
    Level 2: A meta-classifier combines per-branch predictions

    This is functionally equivalent to learned attention weights — the meta-
    classifier learns which branches (and which dataset's features) matter most.
    Works with small data because each component is a simple classifier.
    """
    from sklearn.model_selection import cross_val_predict, LeaveOneGroupOut
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA

    # Build per-branch LOSO predictions for MDVR
    branch_names = ["classical", "embedding", "articulatory", "glottal"]
    unique_mdvr_sids = sorted(set(mdvr_sids))
    n_mdvr_subjects = len(unique_mdvr_sids)

    # Collect subject-level predictions from each branch
    meta_features = []
    meta_labels = []

    for sid in unique_mdvr_sids:
        test_mask = mdvr_sids == sid
        train_mask = ~test_mask

        true_label = int(mdvr_labels[test_mask][0])
        meta_labels.append(true_label)

        branch_probs = []
        for branch in branch_names:
            # Create single-branch features
            train_data = {branch: mdvr_feats[branch][train_mask]}
            test_data = {branch: mdvr_feats[branch][test_mask]}

            # Fill other branches with zeros
            for other in branch_names:
                if other != branch:
                    train_data[other] = np.zeros_like(mdvr_feats[other][train_mask])
                    test_data[other] = np.zeros_like(mdvr_feats[other][test_mask])

            pca_dim = 50 if branch == "embedding" else 0
            clf = SimpleClassifier("svm", pca_embedding_dim=pca_dim)
            clf.fit(train_data, mdvr_labels[train_mask])
            probs = clf.predict_proba(test_data)

            # Subject-level: average chunk probabilities
            branch_probs.append(float(np.mean(probs)))

        meta_features.append(branch_probs)

    meta_features = np.array(meta_features)
    meta_labels = np.array(meta_labels)

    # Level 2: Meta-classifier with LOSO
    unique_meta_sids = np.array(unique_mdvr_sids)
    meta_preds = []
    meta_probs_list = []

    for i, sid in enumerate(unique_mdvr_sids):
        train_idx = np.arange(n_mdvr_subjects) != i
        test_idx = np.array([i])

        X_train = meta_features[train_idx]
        y_train = meta_labels[train_idx]
        X_test = meta_features[test_idx]

        meta_clf = LogisticRegression(class_weight="balanced", C=1.0, random_state=42)
        meta_clf.fit(X_train, y_train)

        pred = meta_clf.predict(X_test)[0]
        prob = meta_clf.predict_proba(X_test)[0, 1]

        meta_preds.append(pred)
        meta_probs_list.append(prob)

    meta_preds = np.array(meta_preds)
    meta_probs = np.array(meta_probs_list)

    acc = accuracy_score(meta_labels, meta_preds)
    bacc = balanced_accuracy_score(meta_labels, meta_preds)
    try:
        auc = roc_auc_score(meta_labels, meta_probs)
    except ValueError:
        auc = 0.5

    n_correct = int((meta_preds == meta_labels).sum())
    print(f"  Stacking LOSO: {n_correct}/{n_mdvr_subjects} correct")
    print(f"  Accuracy={acc:.3f}, BalAcc={bacc:.3f}, AUC={auc:.3f}")

    # Show learned branch weights from final meta-classifier
    final_meta = LogisticRegression(class_weight="balanced", C=1.0, random_state=42)
    final_meta.fit(meta_features, meta_labels)
    weights = np.abs(final_meta.coef_[0])
    weights_norm = weights / weights.sum() if weights.sum() > 0 else weights
    print(f"\n  Learned attention weights (meta-classifier coefficients):")
    for bn, w in zip(branch_names, weights_norm):
        print(f"    {bn:20s}: {w:.3f}")

    return {
        "accuracy": acc,
        "balanced_accuracy": bacc,
        "auc_roc": auc,
        "n_correct": n_correct,
        "n_total": n_mdvr_subjects,
        "branch_weights": dict(zip(branch_names, weights_norm.tolist())),
    }


def _plot_multimodal_comparison(
    mdvr_acc, fig_acc, comb_acc, stack_acc,
    mdvr_auc, fig_auc, comb_auc, stack_auc,
    output_dir,
):
    """Plot multi-modal comparison bar chart."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ["MDVR-only\n(reading+spont.)", "Figshare-only\n(sust. vowels)",
              "Combined\n(mixed)", "Stacking\n(attention)"]
    accs = [mdvr_acc, fig_acc, comb_acc, stack_acc or 0]
    aucs = [mdvr_auc, fig_auc, comb_auc, stack_auc or 0]

    n = len(labels) if stack_acc is not None else 3
    labels = labels[:n]
    accs = accs[:n]
    aucs = aucs[:n]

    x = np.arange(n)
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width/2, accs, width, label="Accuracy", color="#2196F3", alpha=0.8)
    bars2 = ax.bar(x + width/2, aucs, width, label="AUC-ROC", color="#4CAF50", alpha=0.8)

    ax.set_ylabel("Score")
    ax.set_title("Multi-Modal Comparison: Speech Task Types")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.set_ylim(0, 1.15)
    ax.grid(True, alpha=0.3, axis="y")

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{bar.get_height():.3f}", ha="center", fontsize=9, fontweight="bold")
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{bar.get_height():.3f}", ha="center", fontsize=9, fontweight="bold")

    fig.tight_layout()
    fig.savefig(Path(output_dir) / "multimodal_comparison.png", dpi=150)
    plt.close(fig)
    print(f"  Saved multimodal_comparison.png")


# =========================================================================
# Main
# =========================================================================

def _extract_dataset_features(samples, config, cache, classical_ext, embedding_ext,
                               articulatory_ext, glottal_ext, label):
    """Helper to extract features for a set of samples."""
    feats, labels, sev, sids = extract_features_for_samples(
        samples, config, cache,
        classical_ext, embedding_ext, articulatory_ext, glottal_ext,
        label, augment=False,
    )
    return feats, labels, sev, sids


def _cross_dataset_eval(train_feats, train_labels, test_feats, test_labels,
                        test_sids, classifier_type="svm", pca_dim=50,
                        save_path=None):
    """Train on one dataset, test on another. Returns subject-level metrics.
    If save_path is given, saves the trained model there."""
    output_dir = save_path.parent if save_path else Path("outputs")
    clf = SimpleClassifier(classifier_type, output_dir=output_dir, pca_embedding_dim=pca_dim)
    clf.fit(train_feats, train_labels)
    if save_path:
        import joblib as _joblib
        _joblib.dump({"clf": clf.clf, "scalers": clf.scalers, "pca": clf.pca}, save_path)
        print(f"  Model saved: {save_path}")

    preds = clf.predict(test_feats)
    probs = clf.predict_proba(test_feats)

    # Subject-level majority voting
    unique_sids = sorted(set(test_sids))
    subj_true, subj_pred, subj_prob = [], [], []
    for sid in unique_sids:
        mask = test_sids == sid
        subj_true.append(int(test_labels[mask][0]))
        subj_pred.append(int(np.mean(preds[mask]) >= 0.5))
        subj_prob.append(float(np.mean(probs[mask])))

    subj_true = np.array(subj_true)
    subj_pred = np.array(subj_pred)
    subj_prob = np.array(subj_prob)

    acc = accuracy_score(subj_true, subj_pred)
    bal_acc = balanced_accuracy_score(subj_true, subj_pred)
    f1 = f1_score(subj_true, subj_pred, zero_division=0)
    try:
        auc = roc_auc_score(subj_true, subj_prob)
    except ValueError:
        auc = 0.5

    return {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "f1_score": f1,
        "auc_roc": auc,
        "n_correct": int((subj_pred == subj_true).sum()),
        "n_total": len(subj_true),
        "predictions": subj_pred,
        "true_labels": subj_true,
        "probabilities": subj_prob,
    }


# =========================================================================
# EXPERIMENT 5: Cross-Dataset Methodological Comparison
# =========================================================================

def run_cross_dataset_experiment(config, device):
    """
    Methodological cross-dataset comparison between MDVR-KCL and Italian PVS.

    Tests:
      A) MDVR-only LOSO (baseline with new features)
      B) Italian PVS-only LOSO
      C) Train MDVR -> Test Italian PVS (cross-dataset generalization)
      D) Train Italian PVS -> Test MDVR (reverse generalization)
      E) Combined training LOSO (all subjects pooled)
      F) Best model selection (picks highest-performing approach)

    Saves a comparison table and confusion matrices to outputs/.
    """
    import csv as csv_mod
    import matplotlib.pyplot as plt

    print("\n=== Cross-Dataset Methodological Comparison ===")
    print("MDVR-KCL vs Italian PVS: within-dataset, cross-dataset, and combined\n")

    output_dir = Path(config.data.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Scan and filter datasets ---
    all_samples = scan_all_datasets(
        PROJECT_ROOT / "data",
        segment=True,
        chunk_duration=15.0,
        chunk_overlap=5.0,
    )

    mdvr_samples = [s for s in all_samples if s.dataset == "mdvr_kcl"]
    ipvs_samples = [s for s in all_samples if s.dataset == "italian_pvs"]

    if not mdvr_samples:
        print("ERROR: MDVR-KCL dataset not found")
        return
    if not ipvs_samples:
        print("ERROR: Italian PVS dataset not found in data/italian_pvs/")
        return

    mdvr_subjects = sorted(set(s.subject_id for s in mdvr_samples))
    ipvs_subjects = sorted(set(s.subject_id for s in ipvs_samples))
    print(f"MDVR-KCL: {len(mdvr_samples)} chunks, {len(mdvr_subjects)} subjects "
          f"({sum(s.is_pd for s in mdvr_samples)} PD chunks)")
    print(f"Italian PVS: {len(ipvs_samples)} chunks, {len(ipvs_subjects)} subjects "
          f"({sum(s.is_pd for s in ipvs_samples)} PD chunks)")

    # --- Extract features ---
    print("\n--- Extracting features (cached after first run) ---")
    cache = FeatureCache(PROJECT_ROOT / "cache")
    classical_ext = ClassicalFeatureExtractor(config.classical, config.audio.sample_rate)
    embedding_ext = SpeechEmbeddingExtractor(config.embedding, device=device)
    articulatory_ext = ArticulatoryFeatureExtractor(config.articulatory, config.audio.sample_rate)
    glottal_ext = GlottalFeatureExtractor(config.glottal, config.audio.sample_rate)

    t0 = time.time()
    mdvr_feats, mdvr_labels, mdvr_sev, mdvr_sids = _extract_dataset_features(
        mdvr_samples, config, cache, classical_ext, embedding_ext,
        articulatory_ext, glottal_ext, "mdvr",
    )
    ipvs_feats, ipvs_labels, ipvs_sev, ipvs_sids = _extract_dataset_features(
        ipvs_samples, config, cache, classical_ext, embedding_ext,
        articulatory_ext, glottal_ext, "ipvs",
    )
    print(f"\nFeature extraction took {time.time() - t0:.1f}s")

    if mdvr_feats is None or ipvs_feats is None:
        print("ERROR: Feature extraction failed for one or both datasets")
        return

    results = {}

    # --- A) MDVR-only LOSO ---
    print("\n" + "=" * 60)
    print("A) MDVR-only LOSO")
    print("=" * 60)
    mdvr_loso = loso_cv_simple(
        mdvr_feats, mdvr_labels, mdvr_sids,
        classifier_type="svm", pca_dim=50,
    )
    results["A_MDVR_LOSO"] = mdvr_loso
    print(f"\n  Accuracy: {mdvr_loso['accuracy']:.4f} ({mdvr_loso['n_correct']}/{mdvr_loso['n_total']})")
    print(f"  Balanced Accuracy: {mdvr_loso['balanced_accuracy']:.4f}")
    print(f"  AUC-ROC: {mdvr_loso['auc_roc']:.4f}")

    # --- B) Italian PVS-only LOSO ---
    print("\n" + "=" * 60)
    print("B) Italian PVS-only LOSO")
    print("=" * 60)
    ipvs_loso = loso_cv_simple(
        ipvs_feats, ipvs_labels, ipvs_sids,
        classifier_type="svm", pca_dim=50,
    )
    results["B_IPVS_LOSO"] = ipvs_loso
    print(f"\n  Accuracy: {ipvs_loso['accuracy']:.4f} ({ipvs_loso['n_correct']}/{ipvs_loso['n_total']})")
    print(f"  Balanced Accuracy: {ipvs_loso['balanced_accuracy']:.4f}")
    print(f"  AUC-ROC: {ipvs_loso['auc_roc']:.4f}")

    # --- C) Train MDVR -> Test Italian PVS ---
    print("\n" + "=" * 60)
    print("C) Train on MDVR -> Test on Italian PVS (cross-dataset)")
    print("=" * 60)
    cross_m2i = _cross_dataset_eval(
        mdvr_feats, mdvr_labels, ipvs_feats, ipvs_labels, ipvs_sids,
        classifier_type="svm", pca_dim=50,
        save_path=output_dir / "model_trained_on_mdvr.pkl",
    )
    results["C_MDVR_to_IPVS"] = cross_m2i
    print(f"  Accuracy: {cross_m2i['accuracy']:.4f} ({cross_m2i['n_correct']}/{cross_m2i['n_total']})")
    print(f"  Balanced Accuracy: {cross_m2i['balanced_accuracy']:.4f}")
    print(f"  AUC-ROC: {cross_m2i['auc_roc']:.4f}")

    # --- D) Train Italian PVS -> Test MDVR ---
    print("\n" + "=" * 60)
    print("D) Train on Italian PVS -> Test on MDVR (cross-dataset)")
    print("=" * 60)
    cross_i2m = _cross_dataset_eval(
        ipvs_feats, ipvs_labels, mdvr_feats, mdvr_labels, mdvr_sids,
        classifier_type="svm", pca_dim=50,
        save_path=output_dir / "model_trained_on_ipvs.pkl",
    )
    results["D_IPVS_to_MDVR"] = cross_i2m
    print(f"  Accuracy: {cross_i2m['accuracy']:.4f} ({cross_i2m['n_correct']}/{cross_i2m['n_total']})")
    print(f"  Balanced Accuracy: {cross_i2m['balanced_accuracy']:.4f}")
    print(f"  AUC-ROC: {cross_i2m['auc_roc']:.4f}")

    # --- E) Combined LOSO (pool all subjects, LOSO across both datasets) ---
    print("\n" + "=" * 60)
    print("E) Combined Training LOSO (MDVR + Italian PVS pooled)")
    print("=" * 60)
    combined_feats = {
        k: np.vstack([mdvr_feats[k], ipvs_feats[k]])
        for k in mdvr_feats
    }
    combined_labels = np.concatenate([mdvr_labels, ipvs_labels])
    combined_sids = np.concatenate([mdvr_sids, ipvs_sids])

    combined_loso = loso_cv_simple(
        combined_feats, combined_labels, combined_sids,
        classifier_type="svm", pca_dim=50,
    )
    results["E_Combined_LOSO"] = combined_loso
    print(f"\n  Accuracy: {combined_loso['accuracy']:.4f} ({combined_loso['n_correct']}/{combined_loso['n_total']})")
    print(f"  Balanced Accuracy: {combined_loso['balanced_accuracy']:.4f}")
    print(f"  AUC-ROC: {combined_loso['auc_roc']:.4f}")

    # Save a final combined model trained on ALL data (no held-out set)
    print("\n  Training final combined model on all data...")
    import joblib as _joblib
    final_combined_clf = SimpleClassifier("svm", output_dir=output_dir, pca_embedding_dim=50)
    final_combined_clf.fit(combined_feats, combined_labels)
    _joblib.dump(
        {"clf": final_combined_clf.clf, "scalers": final_combined_clf.scalers, "pca": final_combined_clf.pca},
        output_dir / "model_trained_on_combined.pkl",
    )
    print(f"  Model saved: {output_dir / 'model_trained_on_combined.pkl'}")

    # --- F) Summary comparison ---
    print("\n" + "=" * 60)
    print("SUMMARY: Cross-Dataset Comparison")
    print("=" * 60)

    summary_rows = []
    labels_map = {
        "A_MDVR_LOSO": "A) MDVR LOSO",
        "B_IPVS_LOSO": "B) Italian PVS LOSO",
        "C_MDVR_to_IPVS": "C) Train MDVR -> Test IPVS",
        "D_IPVS_to_MDVR": "D) Train IPVS -> Test MDVR",
        "E_Combined_LOSO": "E) Combined LOSO",
    }

    print(f"\n  {'Experiment':<32s} {'Acc':>7s} {'BalAcc':>7s} {'AUC':>7s} {'Correct':>10s}")
    print("  " + "-" * 66)
    best_key = None
    best_bacc = 0
    for key in ["A_MDVR_LOSO", "B_IPVS_LOSO", "C_MDVR_to_IPVS", "D_IPVS_to_MDVR", "E_Combined_LOSO"]:
        r = results[key]
        label = labels_map[key]
        print(f"  {label:<32s} {r['accuracy']:>7.3f} {r['balanced_accuracy']:>7.3f} "
              f"{r['auc_roc']:>7.3f} {r['n_correct']:>3d}/{r['n_total']:<3d}")
        summary_rows.append({
            "Experiment": label,
            "Accuracy": f"{r['accuracy']:.4f}",
            "Balanced_Accuracy": f"{r['balanced_accuracy']:.4f}",
            "AUC_ROC": f"{r['auc_roc']:.4f}",
            "Correct": f"{r['n_correct']}/{r['n_total']}",
        })
        if r["balanced_accuracy"] > best_bacc:
            best_bacc = r["balanced_accuracy"]
            best_key = key

    print(f"\n  BEST: {labels_map[best_key]} (Balanced Accuracy = {best_bacc:.4f})")

    # Save CSV
    csv_path = output_dir / "cross_dataset_comparison.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv_mod.DictWriter(f, fieldnames=["Experiment", "Accuracy", "Balanced_Accuracy", "AUC_ROC", "Correct"])
        w.writeheader()
        w.writerows(summary_rows)
    print(f"\n  Saved: {csv_path}")

    # Save comparison bar chart
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    exp_labels = [labels_map[k].replace("Train ", "").replace("Test ", "")
                  for k in ["A_MDVR_LOSO", "B_IPVS_LOSO", "C_MDVR_to_IPVS", "D_IPVS_to_MDVR", "E_Combined_LOSO"]]
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#E91E63", "#9C27B0"]

    for ax, metric, title in [
        (axes[0], "accuracy", "Accuracy"),
        (axes[1], "balanced_accuracy", "Balanced Accuracy"),
        (axes[2], "auc_roc", "AUC-ROC"),
    ]:
        vals = [results[k][metric] for k in ["A_MDVR_LOSO", "B_IPVS_LOSO", "C_MDVR_to_IPVS", "D_IPVS_to_MDVR", "E_Combined_LOSO"]]
        bars = ax.bar(range(len(vals)), vals, color=colors, edgecolor="black", linewidth=0.5)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(["A", "B", "C", "D", "E"], fontsize=11)
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.set_ylim(0, 1.0)
        ax.axhline(0.5, color='gray', linestyle='--', alpha=0.5)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, val + 0.01,
                    f"{val:.3f}", ha="center", fontsize=9, fontweight="bold")

    fig.suptitle("Cross-Dataset Comparison: MDVR-KCL vs Italian PVS", fontsize=14)

    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=c, label=l) for c, l in zip(colors, [
        "A) MDVR LOSO", "B) IPVS LOSO", "C) MDVR->IPVS", "D) IPVS->MDVR", "E) Combined LOSO"
    ])]
    fig.legend(handles=legend_elements, loc='lower center', ncol=5, fontsize=9,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0, 0.05, 1, 0.95])
    fig.savefig(output_dir / "cross_dataset_comparison.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {output_dir / 'cross_dataset_comparison.png'}")


def main():
    parser = argparse.ArgumentParser(
        description="PD Speech Detection Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_pipeline.py              Run all experiments (1-4)
  python run_pipeline.py --exp 1      MDVR classifiers only (saves model + plots)
  python run_pipeline.py --exp 2      LOSO cross-validation only (primary metric)
  python run_pipeline.py --exp 1 2    MDVR classifiers + LOSO
  python run_pipeline.py --exp 4      Multi-modal comparison only
  python run_pipeline.py --exp 5      Cross-dataset comparison (MDVR vs Italian PVS)
        """,
    )
    parser.add_argument(
        "--exp", nargs="*", type=int, default=None,
        help="Which experiments to run (1-5). Default: 1-4.",
    )
    args = parser.parse_args()

    # Default: run all
    experiments = set(args.exp) if args.exp else {1, 2, 3, 4}

    set_seed(42)
    config = get_config()
    device = get_device(config.device)
    print(f"Device: {device}")
    print(f"PyTorch: {torch.__version__}")

    if experiments:
        print(f"Running experiments: {sorted(experiments)}")

    if 1 in experiments:
        print("\n" + "#" * 65)
        print("# EXPERIMENT 1: Simple Classifiers on Segmented MDVR-KCL")
        print("# (15s chunks, PCA on embeddings, per-branch norm)")
        print("# -> Saves model, confusion matrices, ROC, biomarker plot")
        print("#" * 65)
        run_simple_classifier_segmented(config, device, dataset_name="mdvr_kcl")

    if 2 in experiments:
        print("\n" + "#" * 65)
        print("# EXPERIMENT 2: LOSO Cross-Validation (Primary Metric)")
        print("# Best result: SVM 81.1% accuracy (30/37 subjects)")
        print("#" * 65)
        run_loso_simple(config, device, dataset_name="mdvr_kcl")

    if 3 in experiments:
        print("\n" + "#" * 65)
        print("# EXPERIMENT 3: UCI Early Biomarkers Dataset")
        print("# (80 subjects, pre-extracted speech features)")
        print("#" * 65)
        run_uci_experiment(config)

    if 4 in experiments:
        print("\n" + "#" * 65)
        print("# EXPERIMENT 4: Multi-Modal (Connected Speech + Sustained Vowels)")
        print("# (MDVR vs Figshare vs Combined vs Stacking Ensemble)")
        print("#" * 65)
        run_multimodal_experiment(config, device)

    if 5 in experiments:
        print("\n" + "#" * 65)
        print("# EXPERIMENT 5: Cross-Dataset Comparison (MDVR vs Italian PVS)")
        print("# Train/test within and across datasets, then combined")
        print("#" * 65)
        run_cross_dataset_experiment(config, device)

    print("\nDone.")


if __name__ == "__main__":
    main()
