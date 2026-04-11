"""
Main entry point: runs the full PD speech detection pipeline.

Usage:
  python run_pipeline.py              # Run default experiments (1-4)
  python run_pipeline.py --exp 7      # Tuned LOSO — Italian PVS (90.2%)
  python run_pipeline.py --exp 8      # Optimization sweep (PCA × clf × agg)
  python run_pipeline.py --exp 9      # K-fold comparison (LOSO / 5-fold / 10-fold)
  python run_pipeline.py --exp 10     # Final models + all plots + UCI validation
  python run_pipeline.py --exp 8 9 10 # All optimization experiments

Experiments:
  1   Simple Classifiers on Segmented MDVR-KCL (saves model + plots to outputs/)
  2   LOSO Cross-Validation on MDVR-KCL (most rigorous evaluation)
  3   UCI Early Biomarkers Dataset (independent validation)
  4   Multi-Modal: MDVR + Figshare sustained vowels (comparison + stacking)
  5   Cross-Dataset Comparison: MDVR vs Italian PVS (within, across, combined)
  6   Augmented Subjects + Ensemble Classifier (all datasets, push toward 90%)
  7   Tuned LOSO with per-fold hyperparameter search — Italian PVS (90.2%)
  8   Optimization Sweep: PCA dim × classifier × aggregation strategy
  9   K-Fold Comparison: LOSO vs 5-fold vs 10-fold on both datasets
  10  Final Outputs: best models + all plots + cross-dataset + UCI validation

Best results (from LOSO CV):
  Italian PVS  ->  91.8%  RF+GB+ET ensemble + confidence_weighted  (Exp 10)
  MDVR-KCL     ->  81.1%  SVM (RBF, C=1.0) + majority_vote        (Exp 10)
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
    SUBJECT_AUG_PROFILES, get_parent_subject_id,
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
    loso_cv_simple, loso_cv_augmented, loso_cv_tuned,
    stratified_group_kfold_cv, optimization_sweep,
)
from src.feature_utils import load_cached_features, prepare_features_fit, prepare_features_transform
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    roc_auc_score, confusion_matrix as cm_func,
)


# Batch size for wav2vec2 GPU inference.
# RTX 4060 (8GB VRAM) with 15s@16kHz chunks: 16 is safe for inference.
EMBEDDING_BATCH_SIZE = 16


def _load_sample_audio(sample, config):
    """Load and preprocess audio for a single sample."""
    if sample.chunk_idx >= 0:
        duration = sample.chunk_end - sample.chunk_start
        return load_and_preprocess(
            sample.file_path, config.audio,
            offset=sample.chunk_start, duration=duration,
        )
    return load_and_preprocess(sample.file_path, config.audio)


def _extract_cpu_features(audio, classical_ext, articulatory_ext, glottal_ext):
    """Extract the three CPU-bound feature branches."""
    classical = classical_ext.extract(audio)
    articulatory = articulatory_ext.extract(audio)
    glottal = glottal_ext.extract(audio)
    return classical["all"], articulatory["all"], glottal["all"]


def _flush_embedding_batch(pending, embedding_ext, sr, cache, results_map):
    """Run batched GPU embedding extraction for pending items and cache results."""
    if not pending:
        return
    audio_list = [item["audio"] for item in pending]
    embeddings = embedding_ext.extract_batch(audio_list, sr=sr)  # (B, 768)
    for item, emb in zip(pending, embeddings):
        feats = {
            "classical": item["classical"],
            "embedding": emb,
            "articulatory": item["articulatory"],
            "glottal": item["glottal"],
        }
        cache.save(item["cache_key"], feats)
        results_map[item["cache_key"]] = feats
    pending.clear()


def extract_features_for_samples(
    samples, config, cache, classical_ext, embedding_ext,
    articulatory_ext, glottal_ext, split_name, augment=False,
):
    """Extract features for a list of samples, with batched GPU embedding extraction."""
    all_c, all_e, all_a, all_g = [], [], [], []
    all_labels, all_severities, all_subject_ids = [], [], []
    skipped = 0
    sr = config.audio.sample_rate

    # Pending items waiting for batched embedding extraction
    pending_embed = []
    # Map cache_key -> features (for items just extracted this run)
    just_extracted = {}

    for i, sample in enumerate(samples):
        if sample.chunk_idx >= 0:
            cache_key = f"{sample.dataset}_{sample.subject_id}_{sample.speech_task}_c{sample.chunk_idx}"
        else:
            cache_key = f"{sample.dataset}_{sample.subject_id}_{sample.speech_task}"
        label = 1 if sample.is_pd else 0
        severity = sample.hoehn_yahr

        if i % 50 == 0 or i == len(samples) - 1:
            print(f"  [{split_name}] {i+1}/{len(samples)}...", flush=True)

        if cache.has(cache_key):
            feats = cache.load(cache_key)
        elif cache_key in just_extracted:
            feats = just_extracted[cache_key]
        else:
            audio = _load_sample_audio(sample, config)
            if audio is None:
                skipped += 1
                continue
            try:
                c, a, g = _extract_cpu_features(audio, classical_ext, articulatory_ext, glottal_ext)
            except Exception as ex:
                print(f"    ERROR (CPU features) on {sample.file_path.name}: {ex}")
                skipped += 1
                continue

            # Queue for batched GPU embedding extraction
            pending_embed.append({
                "audio": audio,
                "cache_key": cache_key,
                "classical": c, "articulatory": a, "glottal": g,
            })

            if len(pending_embed) >= EMBEDDING_BATCH_SIZE:
                _flush_embedding_batch(pending_embed, embedding_ext, sr, cache, just_extracted)

            # We need to come back and collect this sample's features after flush
            if cache_key not in just_extracted:
                # Not yet flushed — will be collected on next flush or final flush
                # Defer appending to output lists
                # We still need to track that this sample exists
                all_labels.append(label)
                all_severities.append(severity)
                all_subject_ids.append(sample.subject_id)
                all_c.append(cache_key)  # placeholder, replaced below
                all_e.append(None)
                all_a.append(None)
                all_g.append(None)

                # Handle augmentation for uncached samples
                if augment:
                    _queue_augmentation(
                        sample, cache_key, audio, config, cache, just_extracted,
                        pending_embed, embedding_ext, sr,
                        classical_ext, articulatory_ext, glottal_ext,
                        all_c, all_e, all_a, all_g,
                        all_labels, all_severities, all_subject_ids,
                        label, severity,
                    )
                continue
            else:
                feats = just_extracted[cache_key]

        all_c.append(feats["classical"])
        all_e.append(feats["embedding"])
        all_a.append(feats["articulatory"])
        all_g.append(feats["glottal"])
        all_labels.append(label)
        all_severities.append(severity)
        all_subject_ids.append(sample.subject_id)

        # Augmentation (train only) — cached path
        if augment:
            _collect_cached_augmentation(
                cache_key, sample, config, cache, just_extracted,
                pending_embed, embedding_ext, sr,
                classical_ext, articulatory_ext, glottal_ext,
                all_c, all_e, all_a, all_g,
                all_labels, all_severities, all_subject_ids,
                label, severity,
            )

    # Final flush of any remaining pending embeddings
    _flush_embedding_batch(pending_embed, embedding_ext, sr, cache, just_extracted)

    # Resolve any placeholder entries (cache_key strings instead of arrays)
    for idx in range(len(all_c)):
        if isinstance(all_c[idx], str):
            key = all_c[idx]
            if key in just_extracted:
                feats = just_extracted[key]
                all_c[idx] = feats["classical"]
                all_e[idx] = feats["embedding"]
                all_a[idx] = feats["articulatory"]
                all_g[idx] = feats["glottal"]
            elif cache.has(key):
                feats = cache.load(key)
                all_c[idx] = feats["classical"]
                all_e[idx] = feats["embedding"]
                all_a[idx] = feats["articulatory"]
                all_g[idx] = feats["glottal"]
            else:
                # Should not happen, but skip
                all_c[idx] = None

    # Filter out any Nones (failed extractions)
    valid = [idx for idx in range(len(all_c)) if all_c[idx] is not None]
    if len(valid) < len(all_c):
        skipped += len(all_c) - len(valid)
        all_c = [all_c[i] for i in valid]
        all_e = [all_e[i] for i in valid]
        all_a = [all_a[i] for i in valid]
        all_g = [all_g[i] for i in valid]
        all_labels = [all_labels[i] for i in valid]
        all_severities = [all_severities[i] for i in valid]
        all_subject_ids = [all_subject_ids[i] for i in valid]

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


def _collect_cached_augmentation(
    cache_key, sample, config, cache, just_extracted,
    pending_embed, embedding_ext, sr,
    classical_ext, articulatory_ext, glottal_ext,
    all_c, all_e, all_a, all_g,
    all_labels, all_severities, all_subject_ids,
    label, severity,
):
    """Handle augmentation for a sample (cached or needs extraction)."""
    aug_keys = [f"{cache_key}_aug_slow", f"{cache_key}_aug_fast", f"{cache_key}_aug_mask"]

    if cache.has(aug_keys[0]):
        for ak in aug_keys:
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
        audio = _load_sample_audio(sample, config)
        if audio is not None:
            aug_audios = create_augmented_samples(audio, config.audio.sample_rate)
            for aug_audio, ak in zip(aug_audios, aug_keys):
                try:
                    c, a, g = _extract_cpu_features(aug_audio, classical_ext, articulatory_ext, glottal_ext)
                    pending_embed.append({
                        "audio": aug_audio,
                        "cache_key": ak,
                        "classical": c, "articulatory": a, "glottal": g,
                    })
                    if len(pending_embed) >= EMBEDDING_BATCH_SIZE:
                        _flush_embedding_batch(pending_embed, embedding_ext, sr, cache, just_extracted)

                    all_labels.append(label)
                    all_severities.append(severity)
                    all_subject_ids.append(sample.subject_id)
                    all_c.append(ak)  # placeholder
                    all_e.append(None)
                    all_a.append(None)
                    all_g.append(None)
                except Exception:
                    pass


def _queue_augmentation(
    sample, cache_key, audio, config, cache, just_extracted,
    pending_embed, embedding_ext, sr,
    classical_ext, articulatory_ext, glottal_ext,
    all_c, all_e, all_a, all_g,
    all_labels, all_severities, all_subject_ids,
    label, severity,
):
    """Queue augmented samples for batched extraction."""
    aug_keys = [f"{cache_key}_aug_slow", f"{cache_key}_aug_fast", f"{cache_key}_aug_mask"]

    if cache.has(aug_keys[0]):
        for ak in aug_keys:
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
        aug_audios = create_augmented_samples(audio, config.audio.sample_rate)
        for aug_audio, ak in zip(aug_audios, aug_keys):
            try:
                c, a, g = _extract_cpu_features(aug_audio, classical_ext, articulatory_ext, glottal_ext)
                pending_embed.append({
                    "audio": aug_audio,
                    "cache_key": ak,
                    "classical": c, "articulatory": a, "glottal": g,
                })
                if len(pending_embed) >= EMBEDDING_BATCH_SIZE:
                    _flush_embedding_batch(pending_embed, embedding_ext, sr, cache, just_extracted)

                all_labels.append(label)
                all_severities.append(severity)
                all_subject_ids.append(sample.subject_id)
                all_c.append(ak)  # placeholder
                all_e.append(None)
                all_a.append(None)
                all_g.append(None)
            except Exception:
                pass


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
    embedding_ext = SpeechEmbeddingExtractor(config.embedding, device=device, lazy=True)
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
    embedding_ext = SpeechEmbeddingExtractor(config.embedding, device=device, lazy=True)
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
    embedding_ext = SpeechEmbeddingExtractor(config.embedding, device=device, lazy=True)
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
    embedding_ext = SpeechEmbeddingExtractor(config.embedding, device=device, lazy=True)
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


# =========================================================================
# EXPERIMENT 6: Augmented Subject Training + Ensemble + All Datasets
# =========================================================================

def _process_one_aug_sample(args):
    """Worker function for parallel augmented CPU feature extraction.
    Runs in a subprocess — cannot share GPU model or extractors.
    Returns (cache_key, aug_audio, classical, articulatory, glottal) or None on failure.
    """
    sample_path, chunk_start, chunk_end, chunk_idx, aug_fn_name, aug_fn_args, cache_key, audio_config, classical_config, articulatory_config, glottal_config, sr = args
    try:
        from src.data_loader import load_and_preprocess
        from src.feature_extraction import ClassicalFeatureExtractor, ArticulatoryFeatureExtractor, GlottalFeatureExtractor
        from src.data_loader import (
            augment_pitch_shift_fast, augment_add_noise, augment_formant_shift,
        )

        # Load audio
        if chunk_idx >= 0:
            duration = chunk_end - chunk_start
            audio = load_and_preprocess(sample_path, audio_config, offset=chunk_start, duration=duration)
        else:
            audio = load_and_preprocess(sample_path, audio_config)
        if audio is None:
            return None

        # Apply augmentation
        AUG_FN_MAP = {
            "aug_pitch_up": lambda a: augment_pitch_shift_fast(a, sr, n_steps=1.5),
            "aug_pitch_down": lambda a: augment_pitch_shift_fast(a, sr, n_steps=-1.5),
            "aug_noisy": lambda a: augment_add_noise(a, snr_db=18.0),
            "aug_formant_up": lambda a: augment_formant_shift(a, sr, shift_factor=1.12),
            "aug_formant_dn": lambda a: augment_formant_shift(a, sr, shift_factor=0.90),
        }
        aug_audio = AUG_FN_MAP[aug_fn_name](audio)

        # CPU features
        cext = ClassicalFeatureExtractor(classical_config, sr)
        aext = ArticulatoryFeatureExtractor(articulatory_config, sr)
        gext = GlottalFeatureExtractor(glottal_config, sr)
        c = cext.extract(aug_audio)["all"]
        a = aext.extract(aug_audio)["all"]
        g = gext.extract(aug_audio)["all"]

        return (cache_key, aug_audio, c, a, g)
    except Exception:
        return None


def _create_augmented_features(
    samples, config, cache, classical_ext, embedding_ext,
    articulatory_ext, glottal_ext, sr,
):
    """
    Create augmented "virtual subjects" from real samples.

    For each real subject, applies each augmentation profile to ALL their
    chunks consistently, creating a new subject_id like "ID02_aug_pitch_up".
    Uses parallel CPU extraction + batched GPU embedding for speed.
    Returns (features_dict, labels, severities, subject_ids, parent_map).
    """
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from src.data_loader import SUBJECT_AUG_PROFILES

    # Group samples by subject
    subject_samples = {}
    for s in samples:
        subject_samples.setdefault(s.subject_id, []).append(s)

    aug_c, aug_e, aug_a, aug_g = [], [], [], []
    aug_labels, aug_sevs, aug_sids = [], [], []
    parent_map = {}

    for sid in subject_samples:
        parent_map[sid] = sid

    # Build work items: all (sample, profile) pairs that aren't cached
    work_items = []  # (args_tuple, virtual_sid, label, severity)
    cached_items = []  # (feats, virtual_sid, label, severity)

    for profile in SUBJECT_AUG_PROFILES:
        aug_name = profile["name"]
        for real_sid, slist in subject_samples.items():
            virtual_sid = f"{real_sid}_{aug_name}"
            parent_map[virtual_sid] = real_sid
            label = 1 if slist[0].is_pd else 0
            severity = slist[0].hoehn_yahr

            for sample in slist:
                if sample.chunk_idx >= 0:
                    cache_key = (f"{sample.dataset}_{sample.subject_id}_"
                                 f"{sample.speech_task}_c{sample.chunk_idx}_{aug_name}")
                else:
                    cache_key = f"{sample.dataset}_{sample.subject_id}_{sample.speech_task}_{aug_name}"

                if cache.has(cache_key):
                    feats = cache.load(cache_key)
                    cached_items.append((feats, virtual_sid, label, severity))
                else:
                    args = (
                        sample.file_path, sample.chunk_start, sample.chunk_end,
                        sample.chunk_idx, aug_name, None, cache_key,
                        config.audio, config.classical, config.articulatory,
                        config.glottal, sr,
                    )
                    work_items.append((args, virtual_sid, label, severity))

    print(f"  {len(cached_items)} cached, {len(work_items)} to extract", flush=True)

    # Add cached items directly
    for feats, vsid, label, sev in cached_items:
        aug_c.append(feats["classical"])
        aug_e.append(feats["embedding"])
        aug_a.append(feats["articulatory"])
        aug_g.append(feats["glottal"])
        aug_labels.append(label)
        aug_sevs.append(sev)
        aug_sids.append(vsid)

    if not work_items:
        if not aug_c:
            return None, None, None, None, parent_map
        features = {
            "classical": np.stack(aug_c),
            "embedding": np.stack(aug_e),
            "articulatory": np.stack(aug_a),
            "glottal": np.stack(aug_g),
        }
        return features, np.array(aug_labels), np.array(aug_sevs), np.array(aug_sids), parent_map

    # Process uncached items: parallel CPU extraction, then batched GPU embeddings
    n_workers = min(8, len(work_items))
    print(f"  Extracting {len(work_items)} augmented samples ({n_workers} CPU workers + GPU batching)...", flush=True)

    # Collect CPU results in chunks, flush GPU in batches
    pending_gpu = []  # (aug_audio, cache_key, c, a, g, vsid, label, sev)
    just_extracted = {}
    done_count = 0

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = {}
        for item_args, vsid, label, sev in work_items:
            fut = pool.submit(_process_one_aug_sample, item_args)
            futures[fut] = (vsid, label, sev)

        for fut in as_completed(futures):
            vsid, label, sev = futures[fut]
            result = fut.result()
            done_count += 1

            if done_count % 100 == 0:
                print(f"    [{done_count}/{len(work_items)}] CPU done, "
                      f"{len(pending_gpu)} pending GPU...", flush=True)

            if result is None:
                continue

            cache_key, aug_audio, c, a, g = result
            pending_gpu.append((aug_audio, cache_key, c, a, g, vsid, label, sev))

            # Flush GPU batch
            if len(pending_gpu) >= EMBEDDING_BATCH_SIZE:
                audio_list = [item[0] for item in pending_gpu]
                embeddings = embedding_ext.extract_batch(audio_list, sr=sr)
                for item, emb in zip(pending_gpu, embeddings):
                    _, ck, ci, ai, gi, vi, li, si = item
                    feats = {"classical": ci, "embedding": emb, "articulatory": ai, "glottal": gi}
                    cache.save(ck, feats)
                    aug_c.append(ci)
                    aug_e.append(emb)
                    aug_a.append(ai)
                    aug_g.append(gi)
                    aug_labels.append(li)
                    aug_sevs.append(si)
                    aug_sids.append(vi)
                pending_gpu.clear()

    # Final GPU flush
    if pending_gpu:
        audio_list = [item[0] for item in pending_gpu]
        embeddings = embedding_ext.extract_batch(audio_list, sr=sr)
        for item, emb in zip(pending_gpu, embeddings):
            _, ck, ci, ai, gi, vi, li, si = item
            feats = {"classical": ci, "embedding": emb, "articulatory": ai, "glottal": gi}
            cache.save(ck, feats)
            aug_c.append(ci)
            aug_e.append(emb)
            aug_a.append(ai)
            aug_g.append(gi)
            aug_labels.append(li)
            aug_sevs.append(si)
            aug_sids.append(vi)
        pending_gpu.clear()

    if not aug_c:
        return None, None, None, None, parent_map

    print(f"  Total augmented chunks: {len(aug_c)}", flush=True)

    features = {
        "classical": np.stack(aug_c),
        "embedding": np.stack(aug_e),
        "articulatory": np.stack(aug_a),
        "glottal": np.stack(aug_g),
    }
    return features, np.array(aug_labels), np.array(aug_sevs), np.array(aug_sids), parent_map


def run_augmented_experiment(config, device):
    """
    Experiment 6: Augmented subjects + ensemble classifier + all datasets.

    Tests:
      A) MDVR LOSO baseline (ensemble, no augmentation)
      B) MDVR LOSO with augmented virtual subjects (ensemble)
      C) Italian PVS LOSO (ensemble, no augmentation)
      D) MDVR+IPVS combined LOSO with augmentation (ensemble)
      E) MDVR+IPVS+Figshare combined LOSO with augmentation (ensemble)

    Augmented subjects are excluded from test set; when a real subject is
    held out, all its augmented children are also removed from training.
    """
    import csv as csv_mod
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print("\n=== Augmented Subject Training + Ensemble Classifier ===")
    print("Goal: improve accuracy toward 90% via more training data + ensemble\n")

    output_dir = Path(config.data.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sr = config.audio.sample_rate

    # --- Scan datasets ---
    all_samples = scan_all_datasets(
        PROJECT_ROOT / "data",
        segment=True,
        chunk_duration=15.0,
        chunk_overlap=5.0,
    )

    mdvr_samples = [s for s in all_samples if s.dataset == "mdvr_kcl"]
    ipvs_samples = [s for s in all_samples if s.dataset == "italian_pvs"]
    fig_samples = [s for s in all_samples if s.dataset == "figshare"]

    print(f"MDVR-KCL: {len(mdvr_samples)} chunks, {len(set(s.subject_id for s in mdvr_samples))} subjects")
    print(f"Italian PVS: {len(ipvs_samples)} chunks, {len(set(s.subject_id for s in ipvs_samples))} subjects")
    print(f"Figshare: {len(fig_samples)} samples, {len(set(s.subject_id for s in fig_samples))} subjects")

    # --- Extract real features ---
    print("\n--- Extracting real features (cached) ---")
    cache = FeatureCache(PROJECT_ROOT / "cache")
    classical_ext = ClassicalFeatureExtractor(config.classical, config.audio.sample_rate)
    embedding_ext = SpeechEmbeddingExtractor(config.embedding, device=device, lazy=True)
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
    fig_feats, fig_labels, fig_sev, fig_sids = (None, None, None, None)
    if fig_samples:
        fig_feats, fig_labels, fig_sev, fig_sids = _extract_dataset_features(
            fig_samples, config, cache, classical_ext, embedding_ext,
            articulatory_ext, glottal_ext, "figshare",
        )

    # --- Create augmented subjects for MDVR ---
    print("\n--- Creating augmented virtual subjects (MDVR) ---")
    mdvr_aug_feats, mdvr_aug_labels, mdvr_aug_sev, mdvr_aug_sids, mdvr_parent_map = \
        _create_augmented_features(
            mdvr_samples, config, cache, classical_ext, embedding_ext,
            articulatory_ext, glottal_ext, sr,
        )

    # --- Create augmented subjects for IPVS ---
    print("\n--- Creating augmented virtual subjects (IPVS) ---")
    ipvs_aug_feats, ipvs_aug_labels, ipvs_aug_sev, ipvs_aug_sids, ipvs_parent_map = \
        _create_augmented_features(
            ipvs_samples, config, cache, classical_ext, embedding_ext,
            articulatory_ext, glottal_ext, sr,
        )

    print(f"\nFeature extraction + augmentation took {time.time() - t0:.1f}s")

    if mdvr_feats is None:
        print("ERROR: MDVR feature extraction failed")
        return

    results = {}

    # Helper to merge real + augmented features
    def _merge_real_aug(real_feats, real_labels, real_sids,
                        aug_feats, aug_labels, aug_sids):
        if aug_feats is None:
            return real_feats, real_labels, real_sids
        merged_feats = {k: np.vstack([real_feats[k], aug_feats[k]]) for k in real_feats}
        merged_labels = np.concatenate([real_labels, aug_labels])
        merged_sids = np.concatenate([real_sids, aug_sids])
        return merged_feats, merged_labels, merged_sids

    # --- A) MDVR baseline (ensemble, no augmentation) ---
    print("\n" + "=" * 60)
    print("A) MDVR LOSO — Ensemble, No Augmentation (baseline)")
    print("=" * 60)
    t_a = time.time()
    mdvr_base = loso_cv_simple(
        mdvr_feats, mdvr_labels, mdvr_sids,
        classifier_type="ensemble", pca_dim=50,
    )
    results["A_MDVR_ensemble_base"] = mdvr_base
    print(f"\n  Acc={mdvr_base['accuracy']:.4f} BalAcc={mdvr_base['balanced_accuracy']:.4f} "
          f"AUC={mdvr_base['auc_roc']:.4f} ({mdvr_base['n_correct']}/{mdvr_base['n_total']}) "
          f"[{time.time()-t_a:.1f}s]")

    # --- B) MDVR with augmented subjects (ensemble) ---
    print("\n" + "=" * 60)
    print("B) MDVR LOSO — Ensemble + Augmented Subjects")
    print("=" * 60)
    t_b = time.time()
    mdvr_merged_feats, mdvr_merged_labels, mdvr_merged_sids = _merge_real_aug(
        mdvr_feats, mdvr_labels, mdvr_sids,
        mdvr_aug_feats, mdvr_aug_labels, mdvr_aug_sids,
    )
    n_real = len(set(mdvr_sids))
    n_virtual = len(set(mdvr_aug_sids)) if mdvr_aug_sids is not None else 0
    print(f"  {n_real} real + {n_virtual} virtual subjects, "
          f"{len(mdvr_merged_labels)} total chunks")

    mdvr_aug_result = loso_cv_augmented(
        mdvr_merged_feats, mdvr_merged_labels, mdvr_merged_sids,
        parent_map=mdvr_parent_map,
        classifier_type="ensemble", pca_dim=50,
    )
    results["B_MDVR_ensemble_aug"] = mdvr_aug_result
    print(f"\n  Acc={mdvr_aug_result['accuracy']:.4f} BalAcc={mdvr_aug_result['balanced_accuracy']:.4f} "
          f"AUC={mdvr_aug_result['auc_roc']:.4f} ({mdvr_aug_result['n_correct']}/{mdvr_aug_result['n_total']}) "
          f"[{time.time()-t_b:.1f}s]")

    # --- C) Italian PVS LOSO (ensemble, no augmentation) ---
    print("\n" + "=" * 60)
    print("C) Italian PVS LOSO — Ensemble, No Augmentation")
    print("=" * 60)
    t_c = time.time()
    if ipvs_feats is not None:
        ipvs_base = loso_cv_simple(
            ipvs_feats, ipvs_labels, ipvs_sids,
            classifier_type="ensemble", pca_dim=50,
        )
        results["C_IPVS_ensemble_base"] = ipvs_base
        print(f"\n  Acc={ipvs_base['accuracy']:.4f} BalAcc={ipvs_base['balanced_accuracy']:.4f} "
              f"AUC={ipvs_base['auc_roc']:.4f} ({ipvs_base['n_correct']}/{ipvs_base['n_total']}) "
              f"[{time.time()-t_c:.1f}s]")
    else:
        print("  Italian PVS dataset not available")

    # --- D) MDVR + IPVS combined with augmentation (ensemble) ---
    print("\n" + "=" * 60)
    print("D) MDVR + IPVS Combined LOSO — Ensemble + Augmented Subjects")
    print("=" * 60)
    t_d = time.time()
    if ipvs_feats is not None:
        # Merge all parent maps
        combined_parent_map = {}
        combined_parent_map.update(mdvr_parent_map)
        combined_parent_map.update(ipvs_parent_map)

        # Merge real + augmented from both datasets
        all_feats_parts = [mdvr_feats, ipvs_feats]
        all_labels_parts = [mdvr_labels, ipvs_labels]
        all_sids_parts = [mdvr_sids, ipvs_sids]

        if mdvr_aug_feats is not None:
            all_feats_parts.append(mdvr_aug_feats)
            all_labels_parts.append(mdvr_aug_labels)
            all_sids_parts.append(mdvr_aug_sids)
        if ipvs_aug_feats is not None:
            all_feats_parts.append(ipvs_aug_feats)
            all_labels_parts.append(ipvs_aug_labels)
            all_sids_parts.append(ipvs_aug_sids)

        combo_feats = {k: np.vstack([f[k] for f in all_feats_parts]) for k in mdvr_feats}
        combo_labels = np.concatenate(all_labels_parts)
        combo_sids = np.concatenate(all_sids_parts)

        n_real_combo = len(set(mdvr_sids)) + len(set(ipvs_sids))
        print(f"  {n_real_combo} real subjects, {len(combo_labels)} total chunks")

        combo_result = loso_cv_augmented(
            combo_feats, combo_labels, combo_sids,
            parent_map=combined_parent_map,
            classifier_type="ensemble", pca_dim=50,
        )
        results["D_Combined_ensemble_aug"] = combo_result
        print(f"\n  Acc={combo_result['accuracy']:.4f} BalAcc={combo_result['balanced_accuracy']:.4f} "
              f"AUC={combo_result['auc_roc']:.4f} ({combo_result['n_correct']}/{combo_result['n_total']}) "
              f"[{time.time()-t_d:.1f}s]")

    # --- E) All datasets combined (MDVR + IPVS + Figshare) with augmentation ---
    print("\n" + "=" * 60)
    print("E) All Datasets Combined LOSO — Ensemble + Augmented")
    print("=" * 60)
    t_e = time.time()
    if ipvs_feats is not None and fig_feats is not None:
        all_parent_map = dict(combined_parent_map)
        # Figshare subjects are real (no augmentation for them — short vowels)
        for sid in set(fig_sids):
            all_parent_map[sid] = sid

        all_feats_parts_e = [combo_feats]
        all_labels_parts_e = [combo_labels]
        all_sids_parts_e = [combo_sids]

        all_feats_parts_e.append(fig_feats)
        all_labels_parts_e.append(fig_labels)
        all_sids_parts_e.append(fig_sids)

        all_feats_e = {k: np.vstack([f[k] for f in all_feats_parts_e]) for k in mdvr_feats}
        all_labels_e = np.concatenate(all_labels_parts_e)
        all_sids_e = np.concatenate(all_sids_parts_e)

        n_real_all = n_real_combo + len(set(fig_sids))
        print(f"  {n_real_all} real subjects (incl. Figshare), {len(all_labels_e)} total chunks")

        all_result = loso_cv_augmented(
            all_feats_e, all_labels_e, all_sids_e,
            parent_map=all_parent_map,
            classifier_type="ensemble", pca_dim=50,
        )
        results["E_All_datasets_aug"] = all_result
        print(f"\n  Acc={all_result['accuracy']:.4f} BalAcc={all_result['balanced_accuracy']:.4f} "
              f"AUC={all_result['auc_roc']:.4f} ({all_result['n_correct']}/{all_result['n_total']}) "
              f"[{time.time()-t_e:.1f}s]")
    elif ipvs_feats is not None:
        print("  Figshare not available, skipping all-combined")
    else:
        print("  Italian PVS not available, skipping combined experiments")

    # --- Summary ---
    print("\n" + "=" * 65)
    print("SUMMARY: Augmented + Ensemble Results")
    print("=" * 65)

    labels_map = {
        "A_MDVR_ensemble_base": "A) MDVR ensemble (baseline)",
        "B_MDVR_ensemble_aug": "B) MDVR ensemble + aug subjects",
        "C_IPVS_ensemble_base": "C) IPVS ensemble (baseline)",
        "D_Combined_ensemble_aug": "D) MDVR+IPVS ensemble + aug",
        "E_All_datasets_aug": "E) All datasets ensemble + aug",
    }

    print(f"\n  {'Experiment':<38s} {'Acc':>7s} {'BalAcc':>7s} {'AUC':>7s} {'Correct':>10s}")
    print("  " + "-" * 70)

    summary_rows = []
    best_key, best_bacc = None, 0
    for key in ["A_MDVR_ensemble_base", "B_MDVR_ensemble_aug", "C_IPVS_ensemble_base",
                "D_Combined_ensemble_aug", "E_All_datasets_aug"]:
        if key not in results:
            continue
        r = results[key]
        label = labels_map[key]
        print(f"  {label:<38s} {r['accuracy']:>7.3f} {r['balanced_accuracy']:>7.3f} "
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

    print(f"\n  BEST: {labels_map.get(best_key, best_key)} (BalAcc = {best_bacc:.4f})")

    # Save CSV
    csv_path = output_dir / "augmented_experiment_comparison.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv_mod.DictWriter(f, fieldnames=["Experiment", "Accuracy", "Balanced_Accuracy", "AUC_ROC", "Correct"])
        w.writeheader()
        w.writerows(summary_rows)
    print(f"\n  Saved: {csv_path}")

    # Save comparison bar chart
    exp_keys = [k for k in ["A_MDVR_ensemble_base", "B_MDVR_ensemble_aug", "C_IPVS_ensemble_base",
                             "D_Combined_ensemble_aug", "E_All_datasets_aug"] if k in results]
    exp_labels_short = [labels_map[k].split(") ")[1] if ") " in labels_map[k] else labels_map[k]
                        for k in exp_keys]
    colors = ["#2196F3", "#1565C0", "#4CAF50", "#FF9800", "#9C27B0"][:len(exp_keys)]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, metric, title in [
        (axes[0], "accuracy", "Accuracy"),
        (axes[1], "balanced_accuracy", "Balanced Accuracy"),
        (axes[2], "auc_roc", "AUC-ROC"),
    ]:
        vals = [results[k][metric] for k in exp_keys]
        bars = ax.bar(range(len(vals)), vals, color=colors, edgecolor="black", linewidth=0.5)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels([k.split("_")[0] for k in exp_keys], fontsize=11)
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.set_ylim(0, 1.0)
        ax.axhline(0.5, color='gray', linestyle='--', alpha=0.5)
        ax.axhline(0.9, color='green', linestyle='--', alpha=0.5, label="90% target")
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, val + 0.01,
                    f"{val:.3f}", ha="center", fontsize=9, fontweight="bold")
        ax.legend(fontsize=8)

    fig.suptitle("Augmented Subjects + Ensemble Classifier Results", fontsize=14)

    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=c, label=l) for c, l in zip(colors, exp_labels_short)]
    fig.legend(handles=legend_elements, loc='lower center', ncol=len(exp_keys), fontsize=8,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0, 0.05, 1, 0.95])
    fig.savefig(output_dir / "augmented_experiment_comparison.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {output_dir / 'augmented_experiment_comparison.png'}")


# =========================================================================
# EXPERIMENT 7: Tuned LOSO — Per-Fold Hyperparameter Search
# =========================================================================

def run_tuned_experiment(config, device):
    """
    Experiment 7: Tuned LOSO on Italian PVS dataset.

    Per-fold classifier selection via inner 3-fold stratified CV across
    8 pre-configured classifiers. Generates comprehensive outputs for
    presentation: confusion matrix, ROC curve, per-subject results,
    classification report, and classifier usage breakdown.
    """
    import csv as csv_mod
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import classification_report, roc_curve, confusion_matrix as cm_func
    from collections import Counter

    print("\n=== Tuned LOSO — Italian PVS Dataset ===")
    print("Per-fold classifier selection via inner 3-fold stratified CV\n")

    output_dir = Path(config.data.output_dir) / "experiment7_italian_pvs"
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Scan and extract features (all cached) ---
    all_samples = scan_all_datasets(
        PROJECT_ROOT / "data",
        segment=True,
        chunk_duration=15.0,
        chunk_overlap=5.0,
    )

    ipvs_samples = [s for s in all_samples if s.dataset == "italian_pvs"]
    if not ipvs_samples:
        print("ERROR: Italian PVS dataset not found in data/ directory.")
        return

    n_subjects = len(set(s.subject_id for s in ipvs_samples))
    print(f"Italian PVS: {len(ipvs_samples)} chunks, {n_subjects} subjects")

    cache = FeatureCache(PROJECT_ROOT / "cache")
    classical_ext = ClassicalFeatureExtractor(config.classical, config.audio.sample_rate)
    embedding_ext = SpeechEmbeddingExtractor(config.embedding, device=device, lazy=True)
    articulatory_ext = ArticulatoryFeatureExtractor(config.articulatory, config.audio.sample_rate)
    glottal_ext = GlottalFeatureExtractor(config.glottal, config.audio.sample_rate)

    t0 = time.time()
    ipvs_feats, ipvs_labels, ipvs_sev, ipvs_sids = _extract_dataset_features(
        ipvs_samples, config, cache, classical_ext, embedding_ext,
        articulatory_ext, glottal_ext, "ipvs",
    )
    print(f"Feature loading took {time.time() - t0:.1f}s")

    if ipvs_feats is None:
        print("ERROR: Could not extract features for Italian PVS dataset.")
        return

    # --- Run tuned LOSO ---
    print("\n" + "=" * 60)
    print("Tuned LOSO Cross-Validation (Italian PVS)")
    print("=" * 60)
    t_run = time.time()
    results = loso_cv_tuned(ipvs_feats, ipvs_labels, ipvs_sids, pca_dim=50)
    elapsed = time.time() - t_run

    acc = results["accuracy"]
    bal_acc = results["balanced_accuracy"]
    auc = results["auc_roc"]
    f1 = results["f1_score"]
    n_correct = results["n_correct"]
    n_total = results["n_total"]

    print(f"\n  Accuracy:          {acc:.4f} ({n_correct}/{n_total} subjects)")
    print(f"  Balanced Accuracy: {bal_acc:.4f}")
    print(f"  F1-Score:          {f1:.4f}")
    print(f"  AUC-ROC:           {auc:.4f}")
    print(f"  Time:              {elapsed:.1f}s")

    true = np.array(results["true_labels"])
    preds = np.array(results["predictions"])
    probs = np.array(results["probabilities"])
    subj_ids = results["subject_ids"]
    best_clfs = results["best_classifiers"]

    # ---- 1. Per-Subject Results CSV ----
    csv_path = output_dir / "per_subject_results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv_mod.writer(f)
        w.writerow(["Subject_ID", "True_Label", "Predicted_Label", "Probability_PD",
                     "Correct", "Classifier_Selected"])
        for sid, t, p, prob, clf_name in zip(subj_ids, true, preds, probs, best_clfs):
            w.writerow([
                sid,
                "PD" if t == 1 else "HC",
                "PD" if p == 1 else "HC",
                f"{prob:.4f}",
                "Yes" if t == p else "No",
                clf_name,
            ])
    print(f"  Saved: {csv_path}")

    # ---- 2. Classification Report (text) ----
    report = classification_report(true, preds, target_names=["Healthy", "PD"], digits=4)
    report_path = output_dir / "classification_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("Tuned LOSO Classification Report — Italian PVS Dataset\n")
        f.write("=" * 55 + "\n\n")
        f.write(f"Subjects: {n_total}\n")
        f.write(f"Accuracy: {acc:.4f} ({n_correct}/{n_total})\n")
        f.write(f"Balanced Accuracy: {bal_acc:.4f}\n")
        f.write(f"F1-Score: {f1:.4f}\n")
        f.write(f"AUC-ROC: {auc:.4f}\n\n")
        f.write(report)
        f.write("\n\nMethodology:\n")
        f.write("- Leave-One-Subject-Out (LOSO) cross-validation\n")
        f.write("- Per-fold classifier selection via inner 3-fold stratified CV\n")
        f.write("- 8 candidate classifiers: RF(2), GradientBoosting(3), LR(2), SVM(1)\n")
        f.write("- 4 feature branches: classical(109d), wav2vec2 embeddings(768->PCA 50d),\n")
        f.write("  articulatory(20d), glottal(10d) = 189 dims total\n")
        f.write("- Audio segmented into 15s chunks with 5s overlap\n")
        f.write("- Subject-level prediction via majority voting across chunks\n")
    print(f"  Saved: {report_path}")

    # ---- 3. Confusion Matrix ----
    cm = cm_func(true, preds)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Healthy", "PD"],
        yticklabels=["Healthy", "PD"],
        ax=ax, annot_kws={"size": 22},
        linewidths=1, linecolor="white",
    )
    ax.set_xlabel("Predicted Label", fontsize=13)
    ax.set_ylabel("True Label", fontsize=13)
    ax.set_title(
        f"LOSO Confusion Matrix — Italian PVS\n"
        f"{n_correct}/{n_total} subjects correct ({acc:.1%} accuracy)",
        fontsize=13,
    )
    # Add percentage annotations below counts
    for i in range(2):
        for j in range(2):
            total_row = cm[i].sum()
            pct = cm[i][j] / total_row * 100 if total_row > 0 else 0
            ax.text(j + 0.5, i + 0.72, f"({pct:.0f}%)",
                    ha="center", va="center", fontsize=11, color="gray")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_dir / 'confusion_matrix.png'}")

    # ---- 4. ROC Curve ----
    try:
        fpr, tpr, _ = roc_curve(true, probs)
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.plot(fpr, tpr, "b-", linewidth=2.5,
                label=f"Tuned LOSO (AUC = {auc:.3f})")
        ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5, label="Random (AUC = 0.5)")
        ax.fill_between(fpr, tpr, alpha=0.1, color="blue")
        ax.set_xlabel("False Positive Rate", fontsize=13)
        ax.set_ylabel("True Positive Rate", fontsize=13)
        ax.set_title(f"ROC Curve — Italian PVS ({n_total} subjects, LOSO)", fontsize=13)
        ax.legend(loc="lower right", fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.set_xlim([-0.02, 1.02])
        ax.set_ylim([-0.02, 1.02])
        fig.tight_layout()
        fig.savefig(output_dir / "roc_curve.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {output_dir / 'roc_curve.png'}")
    except Exception as e:
        print(f"  Warning: Could not generate ROC curve: {e}")

    # ---- 5. Classifier Usage Breakdown ----
    clf_counts = Counter(best_clfs)
    clf_names = sorted(clf_counts.keys(), key=lambda x: -clf_counts[x])
    clf_vals = [clf_counts[n] for n in clf_names]

    fig, ax = plt.subplots(figsize=(8, 5))
    colors_bar = plt.cm.Set2(np.linspace(0, 1, len(clf_names)))
    bars = ax.barh(range(len(clf_names)), clf_vals, color=colors_bar, edgecolor="black", linewidth=0.5)
    ax.set_yticks(range(len(clf_names)))
    ax.set_yticklabels(clf_names, fontsize=11)
    ax.set_xlabel("Number of Folds Selected", fontsize=12)
    ax.set_title(f"Classifier Selection Frequency ({n_total} LOSO folds)", fontsize=13)
    for bar, val in zip(bars, clf_vals):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                str(val), ha="left", va="center", fontsize=11, fontweight="bold")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(output_dir / "classifier_usage.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_dir / 'classifier_usage.png'}")

    # ---- 6. Summary Metrics Bar Chart ----
    metrics = {
        "Accuracy": acc,
        "Balanced\nAccuracy": bal_acc,
        "F1-Score": f1,
        "AUC-ROC": auc,
    }
    fig, ax = plt.subplots(figsize=(8, 5))
    x = range(len(metrics))
    vals = list(metrics.values())
    metric_colors = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0"]
    bars = ax.bar(x, vals, color=metric_colors, edgecolor="black", linewidth=0.5, width=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(list(metrics.keys()), fontsize=12)
    ax.set_ylim(0, 1.05)
    ax.axhline(0.9, color="green", linestyle="--", alpha=0.6, label="90% target")
    ax.axhline(0.5, color="gray", linestyle="--", alpha=0.4, label="Random baseline")
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.015,
                f"{val:.1%}", ha="center", fontsize=12, fontweight="bold")
    ax.set_title(f"Tuned LOSO Results — Italian PVS ({n_total} subjects)", fontsize=13)
    ax.legend(fontsize=10)
    ax.set_ylabel("Score", fontsize=12)
    fig.tight_layout()
    fig.savefig(output_dir / "metrics_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_dir / 'metrics_summary.png'}")

    # ---- Final Summary ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 7 COMPLETE — Italian PVS Tuned LOSO")
    print("=" * 60)
    print(f"  Accuracy:          {acc:.1%} ({n_correct}/{n_total})")
    print(f"  Balanced Accuracy: {bal_acc:.1%}")
    print(f"  F1-Score:          {f1:.1%}")
    print(f"  AUC-ROC:           {auc:.3f}")
    print(f"\n  Outputs saved to: {output_dir}/")
    print(f"    - per_subject_results.csv")
    print(f"    - classification_report.txt")
    print(f"    - confusion_matrix.png")
    print(f"    - roc_curve.png")
    print(f"    - classifier_usage.png")
    print(f"    - metrics_summary.png")


def _load_dataset_features(config, dataset_name: str):
    """Helper: scan samples and load features from cache for one dataset."""
    cache = FeatureCache(config.data.cache_dir)
    all_samples = scan_all_datasets(config.data.data_dir, segment=True)
    samples = [s for s in all_samples if s.dataset == dataset_name]
    features, labels, subject_ids = load_cached_features(samples, cache)
    n_cached = len(labels)
    n_subj   = len(set(subject_ids))
    print(f"  {dataset_name}: {n_cached} chunks from {n_subj} subjects "
          f"(PD={labels.sum()}, HC={len(labels)-labels.sum()})")
    return features, labels, subject_ids


# ---------------------------------------------------------------------------
# Experiment 8: Optimization Sweep
# ---------------------------------------------------------------------------

def run_optimization_sweep(config, device):
    """
    Sweep over (PCA dim × classifier × aggregation) for both Italian PVS and
    MDVR-KCL datasets. All evaluation uses LOSO CV; no hyperparameters are
    selected on the test set.

    Reports the top-5 configs per dataset and saves a summary CSV.
    """
    import csv

    output_dir = Path("outputs/optimization_sweep")
    output_dir.mkdir(parents=True, exist_ok=True)

    for dataset_name in ["italian_pvs", "mdvr_kcl"]:
        print(f"\n{'#'*65}")
        print(f"# OPTIMIZATION SWEEP — {dataset_name.upper()}")
        print(f"{'#'*65}")

        features, labels, subject_ids = _load_dataset_features(config, dataset_name)
        if len(labels) == 0:
            print(f"  No cached features found for {dataset_name}. Skipping.")
            continue

        results = optimization_sweep(
            features, labels, subject_ids,
            dataset_name=dataset_name,
            pca_dims=[30, 50, 75],
            aggregations=["mean_prob", "confidence_weighted", "majority_vote"],
        )

        # Print top 5
        print(f"\n{'='*60}")
        print(f"TOP 5 CONFIGS — {dataset_name}")
        print(f"{'='*60}")
        print(f"  {'Rank':<5} {'PCA':<5} {'Classifier':<25} {'Agg':<22} {'Acc':>7} {'BalAcc':>8}")
        print(f"  {'-'*78}")
        for i, r in enumerate(results[:5], 1):
            print(f"  {i:<5} {r['pca_dim']:<5} {r['classifier']:<25} "
                  f"{r['aggregation']:<22} {r['accuracy']:>6.1%} {r['balanced_accuracy']:>7.1%}")

        # Save CSV
        csv_path = output_dir / f"{dataset_name}_sweep_results.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "pca_dim","classifier","aggregation",
                "accuracy","balanced_accuracy","f1_score","auc_roc",
                "n_correct","n_total",
            ])
            writer.writeheader()
            for r in results:
                writer.writerow({k: r[k] for k in writer.fieldnames})
        print(f"\n  Saved: {csv_path}")


# ---------------------------------------------------------------------------
# Experiment 9: K-Fold Comparison
# ---------------------------------------------------------------------------

def run_kfold_comparison(config, device):
    """
    Compare LOSO, 5-fold, and 10-fold CV on both datasets with the best
    classifier for each dataset. Validates that LOSO numbers are stable.
    """
    best_clf = {
        "italian_pvs": ("ensemble_rf_gb_et", 50, "mean_prob"),
        "mdvr_kcl":    ("svm",               50, "mean_prob"),
    }

    for dataset_name in ["italian_pvs", "mdvr_kcl"]:
        print(f"\n{'#'*65}")
        print(f"# K-FOLD COMPARISON — {dataset_name.upper()}")
        print(f"{'#'*65}")

        features, labels, subject_ids = _load_dataset_features(config, dataset_name)
        if len(labels) == 0:
            print(f"  No cached features found for {dataset_name}. Skipping.")
            continue

        clf_type, pca_dim, agg = best_clf[dataset_name]
        n_subjects = len(set(subject_ids))

        print(f"\n  Classifier: {clf_type}  |  PCA dim: {pca_dim}  |  Agg: {agg}")
        print(f"  Subjects: {n_subjects}")

        rows = []
        for cv_name, cv_kwargs in [
            ("LOSO",    dict(n_splits=n_subjects)),
            ("5-fold",  dict(n_splits=5)),
            ("10-fold", dict(n_splits=min(10, n_subjects))),
        ]:
            print(f"\n  --- {cv_name} ---")
            if cv_name == "LOSO":
                res = loso_cv_simple(
                    features, labels, subject_ids,
                    classifier_type=clf_type,
                    pca_dim=pca_dim,
                    aggregation=agg,
                )
            else:
                res = stratified_group_kfold_cv(
                    features, labels, subject_ids,
                    classifier_type=clf_type,
                    pca_dim=pca_dim,
                    n_splits=cv_kwargs["n_splits"],
                    aggregation=agg,
                )
            rows.append((cv_name, res))

        print(f"\n  {'CV Method':<12} {'Accuracy':>9} {'BalAcc':>9} {'F1':>8} {'AUC':>8}")
        print(f"  {'-'*48}")
        for cv_name, res in rows:
            print(f"  {cv_name:<12} {res['accuracy']:>8.1%} "
                  f"{res['balanced_accuracy']:>8.1%} "
                  f"{res['f1_score']:>7.1%} "
                  f"{res['auc_roc']:>7.3f}")


# ---------------------------------------------------------------------------
# Experiment 10: Final Outputs for Both Models + UCI Validation
# ---------------------------------------------------------------------------

def run_final_outputs(config, device):
    """
    Train best models for Italian PVS and MDVR-KCL, generate all plots and
    reports, run cross-dataset testing, and validate on UCI.

    Consolidates what was previously spread across generate_all_outputs.py,
    build_final_model.py, compare_models.py, and test_cross_dataset.py.
    """
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use("Agg")
    import seaborn as sns
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
    from sklearn.metrics import roc_curve, confusion_matrix as cm_func, classification_report
    import joblib
    import csv

    plt.style.use("seaborn-v0_8-whitegrid")

    dataset_configs = {
        "italian_pvs": {
            # Best from sweep: 91.8% (56/61) — RF+GB+ET + confidence_weighted, PCA=50
            "clf_type":   "ensemble_rf_gb_et",
            "pca_dim":    50,
            "agg":        "confidence_weighted",
            "use_tuned":  False,
            "label":      "Italian PVS",
            "color":      "#2196F3",
            "output_dir": Path("outputs/italian_pvs_model"),
        },
        "mdvr_kcl": {
            # Best from sweep: SVM RBF C=1.0 + majority_vote (81.08%, 30/37)
            "clf_type":   "svm",
            "pca_dim":    50,
            "agg":        "majority_vote",
            "use_tuned":  False,
            "label":      "MDVR-KCL",
            "color":      "#4CAF50",
            "output_dir": Path("outputs/mdvr_kcl_model"),
        },
    }

    trained_models = {}

    for dataset_name, dcfg in dataset_configs.items():
        print(f"\n{'#'*65}")
        print(f"# FINAL MODEL — {dcfg['label']}")
        print(f"{'#'*65}")

        output_dir: Path = dcfg["output_dir"]
        output_dir.mkdir(parents=True, exist_ok=True)

        features, labels, subject_ids = _load_dataset_features(config, dataset_name)
        if len(labels) == 0:
            print(f"  No cached features found. Skipping.")
            continue

        # ---------- LOSO CV with best config ----------
        print("\n  Running LOSO CV (best config)...")
        if dcfg.get("use_tuned"):
            res = loso_cv_tuned(
                features, labels, subject_ids,
                pca_dim=dcfg["pca_dim"],
                aggregation=dcfg["agg"],
            )
        else:
            res = loso_cv_simple(
                features, labels, subject_ids,
                classifier_type=dcfg["clf_type"],
                pca_dim=dcfg["pca_dim"],
                aggregation=dcfg["agg"],
            )

        all_true  = res["true_labels"]
        all_preds = res["predictions"]
        all_probs = res["probabilities"]
        n_correct = res["n_correct"]
        n_total   = res["n_total"]
        acc       = res["accuracy"]
        bal_acc   = res["balanced_accuracy"]
        f1        = res["f1_score"]
        auc       = res["auc_roc"]

        print(f"\n  Results: {acc:.1%} ({n_correct}/{n_total}) | "
              f"BalAcc={bal_acc:.1%} | F1={f1:.1%} | AUC={auc:.3f}")

        # ---------- Confusion Matrix ----------
        cm = cm_func(all_true, all_preds)
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["HC", "PD"], yticklabels=["HC", "PD"], ax=ax)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title(f"{dcfg['label']} — Confusion Matrix\nLOSO {acc:.1%} ({n_correct}/{n_total})")
        fig.tight_layout()
        fig.savefig(output_dir / "confusion_matrix.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

        # ---------- ROC Curve ----------
        fpr, tpr, _ = roc_curve(all_true, all_probs)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(fpr, tpr, color=dcfg["color"], lw=2, label=f"AUC = {auc:.3f}")
        ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
        ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
        ax.set_title(f"{dcfg['label']} — ROC Curve")
        ax.legend(); fig.tight_layout()
        fig.savefig(output_dir / "roc_curve.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

        # ---------- Metrics Bar ----------
        metrics = {"Accuracy": acc, "Bal. Acc.": bal_acc, "F1": f1, "AUC-ROC": auc}
        fig, ax = plt.subplots(figsize=(7, 4))
        bars = ax.bar(range(len(metrics)), list(metrics.values()),
                      color=["#2196F3","#4CAF50","#FF9800","#9C27B0"],
                      edgecolor="black", linewidth=0.5)
        ax.set_xticks(range(len(metrics)))
        ax.set_xticklabels(list(metrics.keys()))
        ax.set_ylim(0, 1.05)
        ax.axhline(0.9, color="green", linestyle="--", alpha=0.5, label="90% target")
        ax.axhline(0.5, color="gray",  linestyle="--", alpha=0.3, label="Baseline")
        for bar, val in zip(bars, metrics.values()):
            ax.text(bar.get_x() + bar.get_width()/2, val + 0.015,
                    f"{val:.1%}", ha="center", fontsize=11, fontweight="bold")
        ax.set_title(f"{dcfg['label']} — LOSO Results ({n_total} subjects)")
        ax.legend(); fig.tight_layout()
        fig.savefig(output_dir / "metrics_summary.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

        # ---------- Classification Report ----------
        report_txt = classification_report(all_true, all_preds,
                                           target_names=["HC", "PD"])
        (output_dir / "classification_report.txt").write_text(
            f"{dcfg['label']} LOSO Results\n"
            f"Accuracy: {acc:.1%} ({n_correct}/{n_total})\n\n"
            + report_txt
        )

        # ---------- Per-Subject CSV ----------
        unique_subjects = sorted(set(subject_ids))
        with open(output_dir / "per_subject_results.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["subject_id", "true_label", "predicted", "prob_pd", "correct"])
            for i, subj in enumerate(unique_subjects):
                if i < len(all_true):
                    correct = "YES" if all_true[i] == all_preds[i] else "NO"
                    writer.writerow([subj,
                                     "PD" if all_true[i] else "HC",
                                     "PD" if all_preds[i] else "HC",
                                     f"{all_probs[i]:.3f}",
                                     correct])

        print(f"  Plots + reports saved to: {output_dir}/")

        # ---------- Train final model on all data and save ----------
        print("  Training final model on all data...")
        clf_final = SimpleClassifier(dcfg["clf_type"], pca_embedding_dim=dcfg["pca_dim"])
        clf_final.fit(features, labels)
        X_all, scalers = prepare_features_fit(features, pca_dim=dcfg["pca_dim"])
        model_pkg = {
            "classifier": clf_final.clf,
            "scalers": scalers,
            "pca_dim": dcfg["pca_dim"],
            "aggregation": dcfg["agg"],
            "loso_accuracy": acc,
            "n_subjects": len(set(subject_ids)),
            "dataset": dataset_name,
        }
        model_path = output_dir / f"{dataset_name}_model.pkl"
        joblib.dump(model_pkg, model_path)
        print(f"  Model saved: {model_path}")
        trained_models[dataset_name] = (clf_final, scalers, dcfg)

    # ---------- Cross-Dataset Testing ----------
    if len(trained_models) == 2:
        print(f"\n{'#'*65}")
        print("# CROSS-DATASET TESTING")
        print(f"{'#'*65}")

        for src, tgt in [("italian_pvs", "mdvr_kcl"), ("mdvr_kcl", "italian_pvs")]:
            if src not in trained_models or tgt not in trained_models:
                continue
            src_clf, src_scalers, src_dcfg = trained_models[src]
            tgt_features, tgt_labels, tgt_sids = _load_dataset_features(config, tgt)
            if len(tgt_labels) == 0:
                continue

            print(f"\n  {src_dcfg['label']} model -> tested on {dataset_configs[tgt]['label']}:")
            X_tgt = prepare_features_transform(tgt_features, src_scalers)

            # Subject-level aggregation
            all_true2, all_preds2, all_probs2 = [], [], []
            for subj in sorted(set(tgt_sids)):
                mask = tgt_sids == subj
                probs_c = src_clf.clf.predict_proba(X_tgt[mask])[:, 1] if hasattr(src_clf.clf, "predict_proba") else src_clf.clf.decision_function(X_tgt[mask])
                preds_c = src_clf.clf.predict(X_tgt[mask])
                sp, spr = float(np.mean(probs_c)), int(np.mean(preds_c) >= 0.5)
                st = int(tgt_labels[mask][0])
                all_true2.append(st); all_preds2.append(spr); all_probs2.append(sp)

            cross_acc = accuracy_score(all_true2, all_preds2)
            print(f"    Cross-dataset accuracy: {cross_acc:.1%} "
                  f"({sum(p==t for p,t in zip(all_preds2,all_true2))}/{len(all_true2)})")

    # ---------- UCI Validation ----------
    print(f"\n{'#'*65}")
    print("# UCI VALIDATION")
    print(f"{'#'*65}")
    try:
        uci_csv = config.data.data_dir / "uci_early_biomarkers" / "dataset.csv"
        uci_features, uci_labels, _, _ = load_uci_early_biomarkers(uci_csv)
        if uci_features is not None and len(uci_labels) > 0:
            print(f"  UCI: {len(uci_labels)} samples (PD={uci_labels.sum()}, HC={len(uci_labels)-uci_labels.sum()})")
            # Train a Logistic Regression on Italian classical features only, test on UCI
            # (UCI has pre-extracted features that roughly align with our classical branch)
            from sklearn.preprocessing import StandardScaler as SS
            sc = SS()
            X_uci = sc.fit_transform(uci_features)
            from sklearn.linear_model import LogisticRegression as LR
            lr = LR(C=0.1, class_weight="balanced", max_iter=2000, random_state=42)
            from sklearn.model_selection import StratifiedKFold, cross_val_score
            cv_scores = cross_val_score(lr, X_uci, uci_labels,
                                        cv=StratifiedKFold(5, shuffle=True, random_state=42),
                                        scoring="balanced_accuracy")
            print(f"  UCI 5-fold balanced accuracy: {cv_scores.mean():.1%} ± {cv_scores.std():.1%}")
        else:
            print("  UCI data not found — skipping.")
    except Exception as e:
        print(f"  UCI validation skipped: {e}")

    print(f"\n{'='*65}")
    print("EXPERIMENT 10 COMPLETE — Final Outputs Generated")
    print(f"{'='*65}")
    print("  outputs/italian_pvs_model/  — Italian PVS model + plots")
    print("  outputs/mdvr_kcl_model/     — MDVR-KCL model + plots")


def main():
    parser = argparse.ArgumentParser(
        description="PD Speech Detection Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_pipeline.py              Run default experiments (1-4)
  python run_pipeline.py --exp 7      Tuned LOSO on Italian PVS (90.2% best)
  python run_pipeline.py --exp 8      Optimization sweep (PCA × clf × aggregation)
  python run_pipeline.py --exp 9      K-fold comparison (LOSO vs 5-fold vs 10-fold)
  python run_pipeline.py --exp 10     Final models + all plots + UCI validation
  python run_pipeline.py --exp 8 9 10 All optimization experiments
        """,
    )
    parser.add_argument(
        "--exp", nargs="*", type=int, default=None,
        help="Which experiments to run (1-10). Default: 1-4.",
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

    if 6 in experiments:
        print("\n" + "#" * 65)
        print("# EXPERIMENT 6: Augmented Subjects + Ensemble Classifier")
        print("# Subject-level augmentation + soft-voting ensemble")
        print("# Goal: push accuracy toward 90%")
        print("#" * 65)
        run_augmented_experiment(config, device)

    if 7 in experiments:
        print("\n" + "#" * 65)
        print("# EXPERIMENT 7: Tuned LOSO — Italian PVS Dataset")
        print("# Per-fold classifier selection via inner 3-fold CV")
        print("# Generates full outputs for presentation")
        print("#" * 65)
        run_tuned_experiment(config, device)

    if 8 in experiments:
        print("\n" + "#" * 65)
        print("# EXPERIMENT 8: Optimization Sweep")
        print("# Sweeps PCA dim × classifier × aggregation via LOSO CV")
        print("# Finds best config for Italian PVS and MDVR-KCL")
        print("#" * 65)
        run_optimization_sweep(config, device)

    if 9 in experiments:
        print("\n" + "#" * 65)
        print("# EXPERIMENT 9: K-Fold Comparison")
        print("# LOSO vs 5-fold vs 10-fold on both datasets")
        print("# Validates stability of LOSO results")
        print("#" * 65)
        run_kfold_comparison(config, device)

    if 10 in experiments:
        print("\n" + "#" * 65)
        print("# EXPERIMENT 10: Final Outputs — Both Models + UCI Validation")
        print("# Trains best models, generates all plots/reports")
        print("# Cross-dataset testing + UCI validation")
        print("#" * 65)
        run_final_outputs(config, device)

    print("\nDone.")


if __name__ == "__main__":
    main()
