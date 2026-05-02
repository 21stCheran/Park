"""
Train and evaluate the Italian PVS Parkinson's detection model end-to-end.

Pipeline:
  1. Scan the Italian PVS dataset (one feature vector per (subject, task) recording)
  2. Extract four feature branches per recording (cached on disk after first run):
       - Classical acoustic       (109 dims)
       - wav2vec2 embeddings      (768 dims, reduced to 50 via PCA)
       - Articulatory timing      (20 dims)
       - Glottal / breath         (10 dims)
  3. Run Leave-One-Subject-Out cross-validation with an RF+GB+ET soft-voting
     ensemble over the concatenated 189-dim feature vector
  4. Train a final model on all subjects and persist it to disk
  5. Render every plot and metric file the project ships with (confusion
     matrix, ROC, biomarker importance, severity regression, ...)

Usage:
    python train_italian.py

First run: ~1 hour (wav2vec2 feature extraction).
Subsequent runs: ~30 seconds (features cached in cache/).
"""

from __future__ import annotations

import argparse
import csv
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Dict, Tuple

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    roc_curve,
)
from sklearn.model_selection import LeaveOneGroupOut

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.config import get_config
from src.data_loader import scan_italian_pvs, load_and_preprocess
from src.feature_extraction import (
    ArticulatoryFeatureExtractor,
    ClassicalFeatureExtractor,
    GlottalFeatureExtractor,
    SpeechEmbeddingExtractor,
)
from src.feature_utils import (
    FeatureCache,
    cache_key_for_sample,
    load_cached_features,
    prepare_features_fit,
    prepare_features_transform,
)
from src.simple_classifier import SimpleClassifier, loso_cv
from src.utils import get_device, set_seed

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent
EMBEDDING_BATCH_SIZE = 16  # Tuned for 8 GB VRAM with 15s @ 16 kHz chunks


# ---------------------------------------------------------------------------
# Feature extraction with on-disk caching
# ---------------------------------------------------------------------------

def _flush_embedding_batch(pending, embedding_ext, sr, cache, results):
    """Run batched GPU embedding extraction for a batch of audio clips."""
    if not pending:
        return
    audio_list = [item["audio"] for item in pending]
    embeddings = embedding_ext.extract_batch(audio_list, sr=sr)
    for item, emb in zip(pending, embeddings):
        feats = {
            "classical": item["classical"],
            "embedding": emb,
            "articulatory": item["articulatory"],
            "glottal": item["glottal"],
        }
        cache.save(item["cache_key"], feats)
        results[item["cache_key"]] = feats
    pending.clear()


def extract_features_for_samples(samples, config, cache, classical_ext,
                                 embedding_ext, articulatory_ext, glottal_ext):
    """Extract (or load from cache) the four-branch feature dict for every sample."""
    sr = config.audio.sample_rate
    pending = []
    just_extracted: Dict[str, Dict[str, np.ndarray]] = {}

    for i, sample in enumerate(samples):
        cache_key = cache_key_for_sample(sample)

        if i % 50 == 0 or i == len(samples) - 1:
            print(f"  {i + 1}/{len(samples)}...", flush=True)

        if cache.has(cache_key) or cache_key in just_extracted:
            continue

        # Load only the chunk window (offset/duration) when chunked
        if sample.chunk_idx >= 0:
            duration = sample.chunk_end - sample.chunk_start
            audio = load_and_preprocess(
                sample.file_path, config.audio,
                offset=sample.chunk_start, duration=duration,
            )
        else:
            audio = load_and_preprocess(sample.file_path, config.audio)

        if audio is None:
            continue

        classical = classical_ext.extract(audio)["all"]
        articulatory = articulatory_ext.extract(audio)["all"]
        glottal = glottal_ext.extract(audio)["all"]

        pending.append({
            "audio": audio,
            "classical": classical,
            "articulatory": articulatory,
            "glottal": glottal,
            "cache_key": cache_key,
        })

        if len(pending) >= EMBEDDING_BATCH_SIZE:
            _flush_embedding_batch(pending, embedding_ext, sr, cache, just_extracted)

    _flush_embedding_batch(pending, embedding_ext, sr, cache, just_extracted)


# ---------------------------------------------------------------------------
# Plot rendering
# ---------------------------------------------------------------------------

def plot_confusion_matrix(results, output_dir):
    cm = results["confusion_matrix"]
    n_correct = results["n_correct"]
    n_total = results["n_total"]
    acc = results["accuracy"]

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
        f"LOSO Confusion Matrix - Italian PVS\n"
        f"{n_correct}/{n_total} subjects correct ({acc:.1%} accuracy)",
        fontsize=13,
    )
    for i in range(2):
        for j in range(2):
            row_total = cm[i].sum()
            pct = cm[i][j] / row_total * 100 if row_total > 0 else 0
            ax.text(j + 0.5, i + 0.72, f"({pct:.0f}%)",
                    ha="center", va="center", fontsize=11, color="gray")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_roc_curve(results, output_dir):
    true = results["true_labels"]
    probs = results["probabilities"]
    auc = results["auc_roc"]
    n_total = results["n_total"]

    try:
        fpr, tpr, _ = roc_curve(true, probs)
    except Exception:
        return

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, "b-", linewidth=2.5, label=f"LOSO (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5, label="Random (AUC = 0.5)")
    ax.fill_between(fpr, tpr, alpha=0.1, color="blue")
    ax.set_xlabel("False Positive Rate", fontsize=13)
    ax.set_ylabel("True Positive Rate", fontsize=13)
    ax.set_title(f"ROC Curve - Italian PVS ({n_total} subjects, LOSO)", fontsize=13)
    ax.legend(loc="lower right", fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    fig.tight_layout()
    fig.savefig(output_dir / "roc_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_metrics_summary(results, output_dir):
    metrics = {
        "Accuracy": results["accuracy"],
        "Balanced\nAccuracy": results["balanced_accuracy"],
        "F1-Score": results["f1_score"],
        "AUC-ROC": results["auc_roc"],
    }
    fig, ax = plt.subplots(figsize=(8, 5))
    x = range(len(metrics))
    vals = list(metrics.values())
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0"]
    bars = ax.bar(x, vals, color=colors, edgecolor="black", linewidth=0.5, width=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(list(metrics.keys()), fontsize=12)
    ax.set_ylim(0, 1.05)
    ax.axhline(0.9, color="green", linestyle="--", alpha=0.6, label="90% target")
    ax.axhline(0.5, color="gray", linestyle="--", alpha=0.4, label="Random baseline")
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.015,
                f"{val:.1%}", ha="center", fontsize=12, fontweight="bold")
    ax.set_title(f"LOSO Results - Italian PVS ({results['n_total']} subjects)", fontsize=13)
    ax.legend(fontsize=10)
    ax.set_ylabel("Score", fontsize=12)
    fig.tight_layout()
    fig.savefig(output_dir / "metrics_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_pd_vs_healthy_classification(per_subject_df, output_dir):
    true_num = per_subject_df["true_label"].astype(str).str.upper().map({"HC": 0, "PD": 1}).values
    pred_num = per_subject_df["predicted"].astype(str).str.upper().map({"HC": 0, "PD": 1}).values
    probs = pd.to_numeric(per_subject_df["prob_pd"], errors="coerce").fillna(0.5).values

    cm = confusion_matrix(true_num, pred_num, labels=[0, 1])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["HC", "PD"], yticklabels=["HC", "PD"],
        cbar=False, ax=axes[0],
    )
    axes[0].set_title("Subject-Level Confusion Matrix")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("True")

    prob_df = pd.DataFrame({
        "True class": np.where(true_num == 1, "PD", "HC"),
        "PD probability": probs,
        "Outcome": np.where(true_num == pred_num, "Correct", "Wrong"),
    })
    sns.boxplot(
        data=prob_df, x="True class", y="PD probability",
        order=["HC", "PD"],
        palette={"HC": "#66BB6A", "PD": "#EF5350"},
        linewidth=1, ax=axes[1],
    )
    sns.stripplot(
        data=prob_df, x="True class", y="PD probability",
        order=["HC", "PD"], hue="Outcome",
        palette={"Correct": "#1E88E5", "Wrong": "#F4511E"},
        dodge=False, jitter=0.15, alpha=0.75, size=5, ax=axes[1],
    )
    axes[1].axhline(0.5, color="black", linestyle="--", linewidth=1, alpha=0.7)
    axes[1].set_title("PD Probability by True Class")
    axes[1].set_ylim(0.0, 1.0)
    handles, labels_ = axes[1].get_legend_handles_labels()
    if handles:
        axes[1].legend(handles[:2], labels_[:2], loc="lower right", frameon=True)

    fig.suptitle("Italian PVS - PD vs Healthy Classification", fontsize=12)
    fig.tight_layout()
    fig.savefig(output_dir / "pd_vs_healthy_classification.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_per_subject_results(per_subject_df, output_dir):
    """Vertical bar chart: PD probability for every subject, coloured by correctness."""
    df = per_subject_df.copy()
    df["correct_bool"] = df["correct"].astype(str).str.upper().eq("YES")
    df = df.sort_values(by=["true_label", "prob_pd"], ascending=[True, True]).reset_index(drop=True)
    n = len(df)

    fig, ax = plt.subplots(figsize=(max(10, n * 0.18), 6))
    colors = np.where(df["correct_bool"], "#4CAF50", "#E53935")
    bars = ax.bar(range(n), df["prob_pd"], color=colors, edgecolor="black", linewidth=0.4)

    ax.axhline(0.5, color="black", linestyle="--", linewidth=1, alpha=0.7,
               label="Decision boundary (0.5)")
    ax.set_xticks(range(n))
    ax.set_xticklabels(df["subject_id"], rotation=90, fontsize=7)
    ax.set_ylabel("Predicted PD probability", fontsize=12)
    ax.set_ylim(0, 1.0)
    ax.set_title("Per-Subject LOSO Predictions (sorted by true class, then probability)", fontsize=13)

    correct_handle = plt.Rectangle((0, 0), 1, 1, color="#4CAF50", label="Correct")
    wrong_handle = plt.Rectangle((0, 0), 1, 1, color="#E53935", label="Wrong")
    ax.legend(handles=[correct_handle, wrong_handle, bars[0]] if False else [correct_handle, wrong_handle],
              loc="upper left", fontsize=10)

    fig.tight_layout()
    fig.savefig(output_dir / "per_subject_results.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_classifier_usage(results, output_dir):
    """Single-classifier ensemble: render a simple breakdown of the three voters."""
    members = ["RandomForest", "GradientBoosting", "ExtraTrees"]
    counts = [1, 1, 1]
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.cm.Set2(np.linspace(0, 1, len(members)))
    bars = ax.barh(range(len(members)), counts, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_yticks(range(len(members)))
    ax.set_yticklabels(members, fontsize=11)
    ax.set_xlabel("Voting weight", fontsize=12)
    ax.set_title("Soft-Voting Ensemble Members", fontsize=13)
    for bar in bars:
        ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
                "1.0", ha="left", va="center", fontsize=11, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 1.5)
    fig.tight_layout()
    fig.savefig(output_dir / "classifier_usage.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Biomarker importance (the headline finding: classical features dominate)
# ---------------------------------------------------------------------------

def _branch_slices(features, embedding_reduced_dim):
    dims = {
        "classical": features["classical"].shape[1],
        "embedding": embedding_reduced_dim,
        "articulatory": features["articulatory"].shape[1],
        "glottal": features["glottal"].shape[1],
    }
    out, start = {}, 0
    for b in ("classical", "embedding", "articulatory", "glottal"):
        out[b] = (start, start + dims[b])
        start += dims[b]
    return out


def render_biomarker_outputs(features, labels, model_path, output_dir, perm_repeats=20):
    """Permutation importance + branch-only balanced accuracy per feature branch."""
    pkg = joblib.load(model_path)
    clf = pkg["classifier"]
    scalers = pkg["scalers"]

    X_base = prepare_features_transform(features, scalers)
    baseline_preds = clf.predict(X_base)
    baseline_bal_acc = balanced_accuracy_score(labels, baseline_preds)

    branches = ("classical", "embedding", "articulatory", "glottal")
    rng = np.random.RandomState(42)

    drops = {}
    for branch in branches:
        per_repeat = []
        for _ in range(perm_repeats):
            perm = {k: v.copy() for k, v in features.items()}
            perm[branch] = perm[branch][rng.permutation(len(labels))]
            X_perm = prepare_features_transform(perm, scalers)
            perm_pred = clf.predict(X_perm)
            per_repeat.append(max(0.0, baseline_bal_acc - balanced_accuracy_score(labels, perm_pred)))
        drops[branch] = float(np.mean(per_repeat))

    drop_total = sum(drops.values())
    perm_importance = (
        {k: v / drop_total for k, v in drops.items()}
        if drop_total > 0
        else {k: 0.25 for k in branches}
    )

    emb_reduced_dim = int(getattr(scalers["pca"], "n_components_", 50))
    slices = _branch_slices(features, emb_reduced_dim)

    branch_only_bal_acc = {}
    for branch in branches:
        X_only = np.zeros_like(X_base)
        s, e = slices[branch]
        X_only[:, s:e] = X_base[:, s:e]
        branch_only_bal_acc[branch] = float(balanced_accuracy_score(labels, clf.predict(X_only)))

    bal_total = sum(max(v, 0.0) for v in branch_only_bal_acc.values())
    branch_bal_norm = (
        {k: max(v, 0.0) / bal_total for k, v in branch_only_bal_acc.items()}
        if bal_total > 0
        else {k: 0.25 for k in branches}
    )

    combined_score = {
        b: 0.6 * perm_importance[b] + 0.4 * branch_bal_norm[b]
        for b in branches
    }
    ranked = sorted(branches, key=lambda b: combined_score[b], reverse=True)

    palette = {
        "classical":    "#1976D2",
        "embedding":    "#43A047",
        "articulatory": "#FB8C00",
        "glottal":      "#E53935",
    }
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    y = np.arange(len(ranked))

    axes[0].barh(
        y, [perm_importance[b] * 100 for b in ranked],
        color=[palette[b] for b in ranked],
        edgecolor="black", linewidth=0.5,
    )
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([b.capitalize() for b in ranked])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Permutation Importance (%)")
    axes[0].set_title("Model Sensitivity by Branch")

    axes[1].barh(
        y, [branch_only_bal_acc[b] for b in ranked],
        color=[palette[b] for b in ranked],
        edgecolor="black", linewidth=0.5,
    )
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([b.capitalize() for b in ranked])
    axes[1].invert_yaxis()
    axes[1].set_xlim(0.0, 1.0)
    axes[1].set_xlabel("Branch-Only Balanced Accuracy")
    axes[1].set_title("Interpretability Check (Single Branch Active)")

    fig.suptitle(
        f"Italian PVS - Explainable Biomarker Ranking | Baseline BalAcc={baseline_bal_acc:.1%}",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(output_dir / "biomarker_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    rows = []
    for rank, branch in enumerate(ranked, start=1):
        rows.append({
            "rank": rank,
            "branch": branch,
            "permutation_importance": perm_importance[branch],
            "permutation_importance_pct": perm_importance[branch] * 100.0,
            "branch_only_balanced_accuracy": branch_only_bal_acc[branch],
            "combined_ranking_score": combined_score[branch],
        })
    pd.DataFrame(rows).to_csv(output_dir / "interpretable_biomarker_output.csv", index=False)

    with open(output_dir / "interpretable_biomarker_output.txt", "w", encoding="utf-8") as f:
        f.write("Italian PVS Interpretable Biomarker Output\n")
        f.write("=" * 60 + "\n")
        f.write(f"Baseline balanced accuracy: {baseline_bal_acc:.4f}\n\n")
        f.write("Ranking (highest to lowest contribution):\n")
        for row in rows:
            f.write(
                f"{row['rank']}. {row['branch']} | "
                f"perm={row['permutation_importance_pct']:.2f}% | "
                f"branch-only BalAcc={row['branch_only_balanced_accuracy']:.4f}\n"
            )

    return rows


# ---------------------------------------------------------------------------
# Severity regression (Hoehn & Yahr)
# ---------------------------------------------------------------------------

def _fit_transform_fold(train_feats, test_feats, pca_dim=50):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    tr_parts, te_parts = {}, {}
    for branch in ("classical", "articulatory", "glottal"):
        scaler = StandardScaler()
        tr_parts[branch] = scaler.fit_transform(train_feats[branch])
        te_parts[branch] = scaler.transform(test_feats[branch])

    emb_scaler = StandardScaler()
    emb_tr = emb_scaler.fit_transform(train_feats["embedding"])
    emb_te = emb_scaler.transform(test_feats["embedding"])

    n_comp = max(1, min(pca_dim, emb_tr.shape[0] - 1, emb_tr.shape[1]))
    pca = PCA(n_components=n_comp, random_state=42)
    tr_parts["embedding"] = pca.fit_transform(emb_tr)
    te_parts["embedding"] = pca.transform(emb_te)

    return (
        np.hstack([tr_parts["classical"], tr_parts["embedding"], tr_parts["articulatory"], tr_parts["glottal"]]),
        np.hstack([te_parts["classical"], te_parts["embedding"], te_parts["articulatory"], te_parts["glottal"]]),
    )


def render_severity_outputs(features, labels, severities, subject_ids, output_dir):
    pd_mask = labels == 1
    if pd_mask.sum() < 4:
        return

    pd_feats = {k: v[pd_mask] for k, v in features.items()}
    y = severities[pd_mask]
    groups = subject_ids[pd_mask]

    logo = LeaveOneGroupOut()
    y_pred = np.full_like(y, fill_value=np.nan, dtype=np.float64)

    for tr_idx, te_idx in logo.split(np.zeros(len(y)), y, groups=groups):
        tr_feats = {k: v[tr_idx] for k, v in pd_feats.items()}
        te_feats = {k: v[te_idx] for k, v in pd_feats.items()}
        X_train, X_test = _fit_transform_fold(tr_feats, te_feats, pca_dim=50)
        y_train = y[tr_idx]

        if len(np.unique(y_train)) <= 1:
            fold_pred = np.full(len(te_idx), float(y_train[0]))
        else:
            reg = GradientBoostingRegressor(
                n_estimators=100, max_depth=3, min_samples_leaf=3,
                subsample=0.8, random_state=42,
            )
            reg.fit(X_train, y_train)
            fold_pred = reg.predict(X_test)

        y_pred[te_idx] = np.clip(fold_pred, 0.0, 5.0)

    chunk_mae = mean_absolute_error(y, y_pred)
    chunk_rmse = float(np.sqrt(mean_squared_error(y, y_pred)))

    subj_rows = []
    for sid in sorted(set(groups)):
        m = groups == sid
        subj_rows.append({
            "subject_id": sid,
            "true_severity": float(np.mean(y[m])),
            "predicted_severity": float(np.mean(y_pred[m])),
        })
    subj_df = pd.DataFrame(subj_rows)
    subj_mae = mean_absolute_error(subj_df["true_severity"], subj_df["predicted_severity"])
    subj_rmse = float(np.sqrt(mean_squared_error(subj_df["true_severity"], subj_df["predicted_severity"])))

    plot_min = min(float(np.min(y)), float(np.min(y_pred)), float(subj_df["predicted_severity"].min())) - 0.2
    plot_max = max(float(np.max(y)), float(np.max(y_pred)), float(subj_df["predicted_severity"].max())) + 0.2
    plot_min = max(-0.2, plot_min)
    plot_max = min(5.2, plot_max)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(y, y_pred, alpha=0.45, edgecolors="black", linewidth=0.4, c="#D81B60")
    axes[0].plot([plot_min, plot_max], [plot_min, plot_max], "k--", linewidth=1)
    axes[0].set_xlim(plot_min, plot_max)
    axes[0].set_ylim(plot_min, plot_max)
    axes[0].set_xlabel("Actual Severity (Hoehn & Yahr)")
    axes[0].set_ylabel("Predicted Severity")
    axes[0].set_title(f"Chunk Level | MAE={chunk_mae:.3f}, RMSE={chunk_rmse:.3f}")
    axes[0].grid(True, alpha=0.3)

    axes[1].scatter(subj_df["true_severity"], subj_df["predicted_severity"],
                    s=80, edgecolors="black", linewidth=0.8, c="#1E88E5")
    axes[1].plot([plot_min, plot_max], [plot_min, plot_max], "k--", linewidth=1)
    axes[1].set_xlim(plot_min, plot_max)
    axes[1].set_ylim(plot_min, plot_max)
    axes[1].set_xlabel("Actual Severity (Hoehn & Yahr)")
    axes[1].set_ylabel("Predicted Severity")
    axes[1].set_title(f"Subject Level | MAE={subj_mae:.3f}, RMSE={subj_rmse:.3f}")
    axes[1].grid(True, alpha=0.3)

    fig.suptitle("Italian PVS - Severity Regression (PD subjects only)", fontsize=12)
    fig.tight_layout()
    fig.savefig(output_dir / "severity_scatter.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    pd.DataFrame({
        "subject_id": groups,
        "true_severity": y,
        "predicted_severity": y_pred,
    }).to_csv(output_dir / "severity_regression_chunk_predictions.csv", index=False)
    subj_df.to_csv(output_dir / "severity_regression_subject_predictions.csv", index=False)

    with open(output_dir / "severity_regression_summary.txt", "w", encoding="utf-8") as f:
        f.write("Italian PVS Severity Regression Summary (PD only)\n")
        f.write("=" * 60 + "\n")
        f.write(f"PD chunks: {len(y)}\n")
        f.write(f"PD subjects: {len(subj_df)}\n")
        f.write(f"Unique true severity values: {sorted(set(np.round(y, 3)))}\n\n")
        f.write(f"Chunk-level MAE: {chunk_mae:.4f}\n")
        f.write(f"Chunk-level RMSE: {chunk_rmse:.4f}\n")
        f.write(f"Subject-level MAE: {subj_mae:.4f}\n")
        f.write(f"Subject-level RMSE: {subj_rmse:.4f}\n")
        f.write("\nNote: The Italian PVS distribution does not ship per-subject\n"
                "Hoehn & Yahr scores, so all PD subjects are labelled with a\n"
                "constant severity of 2.0. This regression therefore degenerates\n"
                "to predicting the mean and is included for completeness only.\n")


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------

def write_per_subject_csv(results, output_dir):
    rows = []
    for sid, t, p, prob in zip(
        results["subject_ids"],
        results["true_labels"],
        results["predictions"],
        results["probabilities"],
    ):
        rows.append({
            "subject_id": sid,
            "true_label": "PD" if t == 1 else "HC",
            "predicted": "PD" if p == 1 else "HC",
            "prob_pd": f"{float(prob):.3f}",
            "correct": "YES" if t == p else "NO",
        })
    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "per_subject_results.csv", index=False)
    return df


def write_classification_report(results, output_dir):
    true = results["true_labels"]
    preds = results["predictions"]
    report = classification_report(true, preds, target_names=["HC", "PD"], digits=4)

    with open(output_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write("Italian PVS LOSO Results\n")
        f.write(f"Accuracy: {results['accuracy']:.1%} ({results['n_correct']}/{results['n_total']})\n\n")
        f.write(report)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train Italian PVS Parkinson's detector.")
    parser.add_argument("--skip-loso", action="store_true",
                        help="Skip the LOSO cross-validation (only train final model + plots).")
    parser.add_argument("--skip-biomarker", action="store_true",
                        help="Skip the biomarker permutation importance analysis.")
    parser.add_argument("--perm-repeats", type=int, default=20,
                        help="Permutations per branch when computing biomarker importance.")
    parser.add_argument("--output-subdir", default="italian_pvs_model",
                        help="Subdirectory under outputs/ to write artefacts to.")
    args = parser.parse_args()

    set_seed(42)
    sns.set_theme(style="whitegrid")

    config = get_config()
    device = get_device(config.device)
    config.device = device
    output_dir = Path(config.data.output_dir) / args.output_subdir
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device}")
    print(f"Output directory: {output_dir}")

    # 1. Scan dataset
    print("\n[1/5] Scanning Italian PVS dataset...")
    samples = scan_italian_pvs(PROJECT_ROOT / "data")
    if not samples:
        print("ERROR: No Italian PVS recordings found under data/italian_pvs/.")
        print("       Download the dataset from IEEE DataPort and place it there.")
        return
    n_subjects = len(set(s.subject_id for s in samples))
    print(f"  {len(samples)} recordings across {n_subjects} subjects")

    # 2. Extract / load cached features
    print("\n[2/5] Extracting features (uses cache/ when available)...")
    cache = FeatureCache(PROJECT_ROOT / "cache")
    classical_ext = ClassicalFeatureExtractor(config.classical, config.audio.sample_rate)
    articulatory_ext = ArticulatoryFeatureExtractor(config.articulatory, config.audio.sample_rate)
    glottal_ext = GlottalFeatureExtractor(config.glottal, config.audio.sample_rate)
    embedding_ext = SpeechEmbeddingExtractor(config.embedding, device=device, lazy=True)

    t0 = time.time()
    extract_features_for_samples(
        samples, config, cache,
        classical_ext, embedding_ext, articulatory_ext, glottal_ext,
    )
    print(f"  Feature stage took {time.time() - t0:.1f}s")

    features, labels, severities, subject_ids = load_cached_features(samples, cache)
    if len(labels) == 0:
        print("ERROR: Feature extraction did not produce any cached features.")
        return
    print(f"  Loaded {len(labels)} chunks "
          f"({int(labels.sum())} PD, {int(len(labels) - labels.sum())} HC)")

    # 3. LOSO cross-validation
    if args.skip_loso:
        print("\n[3/5] Skipping LOSO (per --skip-loso)")
        loso_results = None
    else:
        print("\n[3/5] Running Leave-One-Subject-Out cross-validation...")
        t0 = time.time()
        loso_results = loso_cv(
            features, labels, subject_ids,
            classifier_type="ensemble_rf_gb_et",
            pca_dim=50,
            aggregation="confidence_weighted",
            verbose=True,
        )
        print(f"\n  LOSO completed in {time.time() - t0:.1f}s")
        print(f"  Accuracy:          {loso_results['accuracy']:.1%} "
              f"({loso_results['n_correct']}/{loso_results['n_total']})")
        print(f"  Balanced Accuracy: {loso_results['balanced_accuracy']:.1%}")
        print(f"  F1-Score:          {loso_results['f1_score']:.1%}")
        print(f"  AUC-ROC:           {loso_results['auc_roc']:.3f}")

    # 4. Train final model on all subjects and persist
    print("\n[4/5] Training final model on all subjects...")
    final_clf = SimpleClassifier(
        classifier_type="ensemble_rf_gb_et",
        output_dir=output_dir,
        pca_embedding_dim=50,
    )
    final_clf.fit(features, labels)
    model_path = final_clf.save(output_dir / "italian_pvs_model.pkl")
    # Also write the legacy filename so older notebooks/scripts keep working
    final_clf.save(output_dir / "classifier.pkl")
    print(f"  Saved: {model_path}")

    # 5. Render plots and metrics
    print("\n[5/5] Rendering plots and metric files...")
    if loso_results is not None:
        plot_confusion_matrix(loso_results, output_dir)
        plot_roc_curve(loso_results, output_dir)
        plot_metrics_summary(loso_results, output_dir)
        plot_classifier_usage(loso_results, output_dir)
        write_classification_report(loso_results, output_dir)

        per_subject_df = write_per_subject_csv(loso_results, output_dir)
        plot_pd_vs_healthy_classification(per_subject_df, output_dir)
        plot_per_subject_results(per_subject_df, output_dir)

    if not args.skip_biomarker:
        print("  Computing biomarker importance (permutation + branch-only)...")
        rows = render_biomarker_outputs(
            features, labels, model_path, output_dir,
            perm_repeats=args.perm_repeats,
        )
        print("  Branch ranking:")
        for r in rows:
            print(f"    {r['rank']}. {r['branch']:12s} "
                  f"perm={r['permutation_importance_pct']:5.2f}%  "
                  f"branch-only BalAcc={r['branch_only_balanced_accuracy']:.3f}")

    print("  Computing severity regression (PD subjects, LOGO)...")
    render_severity_outputs(features, labels, severities, subject_ids, output_dir)

    print(f"\nDone. Artefacts written to: {output_dir}/")


if __name__ == "__main__":
    main()
