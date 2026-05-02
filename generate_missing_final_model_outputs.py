"""
Generate missing final-model outputs for Italian PVS and MDVR-KCL.

This script is standalone and does not modify the existing training pipeline.
It writes additional outputs into:
  - outputs/italian_pvs_model/
  - outputs/mdvr_kcl_model/

Generated artifacts per dataset:
  - pd_vs_healthy_classification.png
  - severity_scatter.png
  - severity_regression_summary.txt
  - severity_regression_chunk_predictions.csv
  - severity_regression_subject_predictions.csv
  - biomarker_importance.png
  - interpretable_biomarker_output.csv
  - interpretable_biomarker_output.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler

from src.config import get_config
from src.data_loader import scan_all_datasets
from src.feature_utils import prepare_features_transform
from src.simple_classifier import loso_cv_simple
from src.train import FeatureCache

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


DATASET_SPECS = {
    "italian_pvs": {
        "label": "Italian PVS",
        "classifier_type": "ensemble_rf_gb_et",
        "pca_dim": 50,
        "aggregation": "confidence_weighted",
        "output_dir": Path("outputs/italian_pvs_model"),
        "model_file": "italian_pvs_model.pkl",
    },
    "mdvr_kcl": {
        "label": "MDVR-KCL",
        "classifier_type": "svm",
        "pca_dim": 50,
        "aggregation": "majority_vote",
        "output_dir": Path("outputs/mdvr_kcl_model"),
        "model_file": "mdvr_kcl_model.pkl",
    },
}


def _cache_key_for_sample(sample) -> str:
    if sample.chunk_idx >= 0:
        return f"{sample.dataset}_{sample.subject_id}_{sample.speech_task}_c{sample.chunk_idx}"
    return f"{sample.dataset}_{sample.subject_id}_{sample.speech_task}"


def load_cached_features_with_metadata(samples, cache: FeatureCache):
    """Load cached branch features plus labels, severities, and subject ids."""
    all_c, all_e, all_a, all_g = [], [], [], []
    all_labels, all_sev, all_sids = [], [], []

    for sample in samples:
        key = _cache_key_for_sample(sample)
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
    labels = np.array(all_labels, dtype=np.int64)
    severities = np.array(all_sev, dtype=np.float32)
    subject_ids = np.array(all_sids)
    return features, labels, severities, subject_ids


def _safe_pd_probs(clf, X: np.ndarray) -> np.ndarray:
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X)[:, 1]
    if hasattr(clf, "decision_function"):
        scores = clf.decision_function(X)
        scores = np.asarray(scores).reshape(-1)
        return 1.0 / (1.0 + np.exp(-scores))
    return clf.predict(X).astype(float)


def _load_or_compute_subject_predictions(
    output_dir: Path,
    features: Dict[str, np.ndarray],
    labels: np.ndarray,
    subject_ids: np.ndarray,
    classifier_type: str,
    pca_dim: int,
    aggregation: str,
) -> pd.DataFrame:
    csv_path = output_dir / "per_subject_results.csv"
    if csv_path.exists():
        df = None
        for enc in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
            try:
                df = pd.read_csv(csv_path, encoding=enc)
                break
            except UnicodeDecodeError:
                continue
        if df is None:
            raise UnicodeDecodeError("csv", b"", 0, 1, f"Unable to decode {csv_path}")
        needed_cols = {"subject_id", "true_label", "predicted", "prob_pd"}
        if needed_cols.issubset(set(df.columns)):
            return df

    print(f"  per_subject_results.csv missing/incomplete in {output_dir}, recomputing LOSO")
    res = loso_cv_simple(
        features,
        labels,
        subject_ids,
        classifier_type=classifier_type,
        pca_dim=pca_dim,
        aggregation=aggregation,
    )
    subject_order = sorted(set(subject_ids))
    df = pd.DataFrame(
        {
            "subject_id": subject_order,
            "true_label": ["PD" if y == 1 else "HC" for y in res["true_labels"]],
            "predicted": ["PD" if y == 1 else "HC" for y in res["predictions"]],
            "prob_pd": res["probabilities"],
            "correct": [
                "YES" if t == p else "NO"
                for t, p in zip(res["true_labels"], res["predictions"])
            ],
        }
    )
    df.to_csv(csv_path, index=False)
    return df


def save_pd_vs_healthy_classification_plot(df: pd.DataFrame, output_dir: Path, dataset_label: str):
    """Create an explicit PD-vs-Healthy classification figure."""
    true_num = df["true_label"].astype(str).str.upper().map({"HC": 0, "PD": 1}).values
    pred_num = df["predicted"].astype(str).str.upper().map({"HC": 0, "PD": 1}).values
    probs = pd.to_numeric(df["prob_pd"], errors="coerce").fillna(0.5).values

    acc = accuracy_score(true_num, pred_num)
    bal_acc = balanced_accuracy_score(true_num, pred_num)
    f1 = f1_score(true_num, pred_num, zero_division=0)
    try:
        auc = roc_auc_score(true_num, probs)
    except Exception:
        auc = 0.5

    cm = confusion_matrix(true_num, pred_num, labels=[0, 1])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["HC", "PD"],
        yticklabels=["HC", "PD"],
        cbar=False,
        ax=axes[0],
    )
    axes[0].set_title("Subject-Level Confusion Matrix")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("True")

    prob_df = pd.DataFrame(
        {
            "True class": np.where(true_num == 1, "PD", "HC"),
            "PD probability": probs,
            "Outcome": np.where(true_num == pred_num, "Correct", "Wrong"),
        }
    )
    sns.boxplot(
        data=prob_df,
        x="True class",
        y="PD probability",
        order=["HC", "PD"],
        palette={"HC": "#66BB6A", "PD": "#EF5350"},
        linewidth=1,
        ax=axes[1],
    )
    sns.stripplot(
        data=prob_df,
        x="True class",
        y="PD probability",
        order=["HC", "PD"],
        hue="Outcome",
        palette={"Correct": "#1E88E5", "Wrong": "#F4511E"},
        dodge=False,
        jitter=0.15,
        alpha=0.75,
        size=5,
        ax=axes[1],
    )
    axes[1].axhline(0.5, color="black", linestyle="--", linewidth=1, alpha=0.7)
    axes[1].set_title("PD Probability by True Class")
    axes[1].set_ylim(0.0, 1.0)
    handles, labels = axes[1].get_legend_handles_labels()
    if handles:
        axes[1].legend(handles[:2], labels[:2], loc="lower right", frameon=True)

    fig.suptitle(
        f"{dataset_label} - PD vs Healthy Classification | "
        f"Acc={acc:.1%}, BalAcc={bal_acc:.1%}, F1={f1:.1%}, AUC={auc:.3f}",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(output_dir / "pd_vs_healthy_classification.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _branch_slices(features: Dict[str, np.ndarray], embedding_reduced_dim: int):
    dims = {
        "classical": features["classical"].shape[1],
        "embedding": embedding_reduced_dim,
        "articulatory": features["articulatory"].shape[1],
        "glottal": features["glottal"].shape[1],
    }
    sl = {}
    start = 0
    for b in ["classical", "embedding", "articulatory", "glottal"]:
        end = start + dims[b]
        sl[b] = (start, end)
        start = end
    return sl


def save_biomarker_outputs(
    features: Dict[str, np.ndarray],
    labels: np.ndarray,
    model_pkg_path: Path,
    output_dir: Path,
    dataset_label: str,
    perm_repeats: int,
):
    """Generate explainable biomarker ranking and interpretable biomarker outputs."""
    if not model_pkg_path.exists():
        raise FileNotFoundError(f"Missing model package: {model_pkg_path}")

    pkg = joblib.load(model_pkg_path)
    clf = pkg["classifier"]
    scalers = pkg["scalers"]

    X_base = prepare_features_transform(features, scalers)
    baseline_preds = clf.predict(X_base)
    baseline_bal_acc = balanced_accuracy_score(labels, baseline_preds)

    branches = ["classical", "embedding", "articulatory", "glottal"]
    rng = np.random.RandomState(42)

    drops = {}
    for branch in branches:
        branch_drops = []
        for _ in range(perm_repeats):
            perm_feats = {k: v.copy() for k, v in features.items()}
            perm_idx = rng.permutation(len(labels))
            perm_feats[branch] = perm_feats[branch][perm_idx]
            X_perm = prepare_features_transform(perm_feats, scalers)
            perm_pred = clf.predict(X_perm)
            perm_bal_acc = balanced_accuracy_score(labels, perm_pred)
            branch_drops.append(max(0.0, baseline_bal_acc - perm_bal_acc))
        drops[branch] = float(np.mean(branch_drops))

    drop_total = sum(drops.values())
    if drop_total > 0:
        perm_importance = {k: v / drop_total for k, v in drops.items()}
    else:
        perm_importance = {k: 0.25 for k in branches}

    emb_reduced_dim = int(getattr(scalers["pca"], "n_components_", 50))
    slices = _branch_slices(features, emb_reduced_dim)

    branch_only_bal_acc = {}
    for branch in branches:
        X_only = np.zeros_like(X_base)
        s, e = slices[branch]
        X_only[:, s:e] = X_base[:, s:e]
        only_pred = clf.predict(X_only)
        branch_only_bal_acc[branch] = float(balanced_accuracy_score(labels, only_pred))

    branch_bal_total = sum(max(v, 0.0) for v in branch_only_bal_acc.values())
    if branch_bal_total > 0:
        branch_bal_norm = {
            k: max(v, 0.0) / branch_bal_total for k, v in branch_only_bal_acc.items()
        }
    else:
        branch_bal_norm = {k: 0.25 for k in branches}

    combined_score = {
        b: 0.6 * perm_importance[b] + 0.4 * branch_bal_norm[b]
        for b in branches
    }
    ranked = sorted(branches, key=lambda b: combined_score[b], reverse=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    palette = {
        "classical": "#1976D2",
        "embedding": "#43A047",
        "articulatory": "#FB8C00",
        "glottal": "#E53935",
    }

    y = np.arange(len(ranked))
    axes[0].barh(
        y,
        [perm_importance[b] * 100 for b in ranked],
        color=[palette[b] for b in ranked],
        edgecolor="black",
        linewidth=0.5,
    )
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([b.capitalize() for b in ranked])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Permutation Importance (%)")
    axes[0].set_title("Model Sensitivity by Branch")

    axes[1].barh(
        y,
        [branch_only_bal_acc[b] for b in ranked],
        color=[palette[b] for b in ranked],
        edgecolor="black",
        linewidth=0.5,
    )
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([b.capitalize() for b in ranked])
    axes[1].invert_yaxis()
    axes[1].set_xlim(0.0, 1.0)
    axes[1].set_xlabel("Branch-Only Balanced Accuracy")
    axes[1].set_title("Interpretability Check (Single Branch Active)")

    fig.suptitle(
        f"{dataset_label} - Explainable Biomarker Ranking | Baseline BalAcc={baseline_bal_acc:.1%}",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(output_dir / "biomarker_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    rows = []
    for rank, branch in enumerate(ranked, start=1):
        rows.append(
            {
                "rank": rank,
                "branch": branch,
                "permutation_importance": perm_importance[branch],
                "permutation_importance_pct": perm_importance[branch] * 100.0,
                "branch_only_balanced_accuracy": branch_only_bal_acc[branch],
                "combined_ranking_score": combined_score[branch],
            }
        )

    pd.DataFrame(rows).to_csv(output_dir / "interpretable_biomarker_output.csv", index=False)

    with open(output_dir / "interpretable_biomarker_output.txt", "w", encoding="utf-8") as f:
        f.write(f"{dataset_label} Interpretable Biomarker Output\n")
        f.write("=" * 60 + "\n")
        f.write(f"Baseline balanced accuracy: {baseline_bal_acc:.4f}\n\n")
        f.write("Ranking (highest to lowest contribution):\n")
        for row in rows:
            f.write(
                f"{row['rank']}. {row['branch']} | "
                f"perm={row['permutation_importance_pct']:.2f}% | "
                f"branch-only BalAcc={row['branch_only_balanced_accuracy']:.4f}\n"
            )


def _fit_transform_fold(
    train_feats: Dict[str, np.ndarray],
    test_feats: Dict[str, np.ndarray],
    pca_dim: int = 50,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit per-branch scalers/PCA on train fold and transform both sets."""
    tr_parts = {}
    te_parts = {}

    for branch in ["classical", "articulatory", "glottal"]:
        scaler = StandardScaler()
        tr_parts[branch] = scaler.fit_transform(train_feats[branch])
        te_parts[branch] = scaler.transform(test_feats[branch])

    emb_scaler = StandardScaler()
    emb_tr = emb_scaler.fit_transform(train_feats["embedding"])
    emb_te = emb_scaler.transform(test_feats["embedding"])

    n_comp = min(pca_dim, emb_tr.shape[0] - 1, emb_tr.shape[1])
    n_comp = max(1, int(n_comp))
    pca = PCA(n_components=n_comp, random_state=42)
    tr_parts["embedding"] = pca.fit_transform(emb_tr)
    te_parts["embedding"] = pca.transform(emb_te)

    X_train = np.hstack(
        [
            tr_parts["classical"],
            tr_parts["embedding"],
            tr_parts["articulatory"],
            tr_parts["glottal"],
        ]
    )
    X_test = np.hstack(
        [
            te_parts["classical"],
            te_parts["embedding"],
            te_parts["articulatory"],
            te_parts["glottal"],
        ]
    )
    return X_train, X_test


def save_severity_outputs(
    features: Dict[str, np.ndarray],
    labels: np.ndarray,
    severities: np.ndarray,
    subject_ids: np.ndarray,
    output_dir: Path,
    dataset_label: str,
):
    """Generate severity score regression outputs (PD samples only)."""
    pd_mask = labels == 1
    if pd_mask.sum() < 4:
        raise RuntimeError(f"Not enough PD samples for severity regression in {dataset_label}")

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
                n_estimators=100,
                max_depth=3,
                min_samples_leaf=3,
                subsample=0.8,
                random_state=42,
            )
            reg.fit(X_train, y_train)
            fold_pred = reg.predict(X_test)

        y_pred[te_idx] = np.clip(fold_pred, 0.0, 5.0)

    if np.isnan(y_pred).any():
        raise RuntimeError(f"Severity regression failed to predict some samples for {dataset_label}")

    chunk_mae = mean_absolute_error(y, y_pred)
    chunk_rmse = float(np.sqrt(mean_squared_error(y, y_pred)))

    subj_rows = []
    for sid in sorted(set(groups)):
        m = groups == sid
        subj_rows.append(
            {
                "subject_id": sid,
                "true_severity": float(np.mean(y[m])),
                "predicted_severity": float(np.mean(y_pred[m])),
            }
        )
    subj_df = pd.DataFrame(subj_rows)
    subj_true = subj_df["true_severity"].values
    subj_pred = subj_df["predicted_severity"].values
    subj_mae = mean_absolute_error(subj_true, subj_pred)
    subj_rmse = float(np.sqrt(mean_squared_error(subj_true, subj_pred)))

    plot_min = min(float(np.min(y)), float(np.min(y_pred)), float(np.min(subj_pred))) - 0.2
    plot_max = max(float(np.max(y)), float(np.max(y_pred)), float(np.max(subj_pred))) + 0.2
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

    axes[1].scatter(subj_true, subj_pred, s=80, edgecolors="black", linewidth=0.8, c="#1E88E5")
    axes[1].plot([plot_min, plot_max], [plot_min, plot_max], "k--", linewidth=1)
    axes[1].set_xlim(plot_min, plot_max)
    axes[1].set_ylim(plot_min, plot_max)
    axes[1].set_xlabel("Actual Severity (Hoehn & Yahr)")
    axes[1].set_ylabel("Predicted Severity")
    axes[1].set_title(f"Subject Level | MAE={subj_mae:.3f}, RMSE={subj_rmse:.3f}")
    axes[1].grid(True, alpha=0.3)

    fig.suptitle(f"{dataset_label} - Severity Score Regression (PD Only)", fontsize=12)
    fig.tight_layout()
    fig.savefig(output_dir / "severity_scatter.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    chunk_df = pd.DataFrame(
        {
            "subject_id": groups,
            "true_severity": y,
            "predicted_severity": y_pred,
        }
    )
    chunk_df.to_csv(output_dir / "severity_regression_chunk_predictions.csv", index=False)
    subj_df.to_csv(output_dir / "severity_regression_subject_predictions.csv", index=False)

    with open(output_dir / "severity_regression_summary.txt", "w", encoding="utf-8") as f:
        f.write(f"{dataset_label} Severity Regression Summary (PD Only)\n")
        f.write("=" * 60 + "\n")
        f.write(f"PD chunks: {len(y)}\n")
        f.write(f"PD subjects: {len(subj_df)}\n")
        f.write(f"Unique true severity values: {sorted(set(np.round(y, 3)))}\n\n")
        f.write(f"Chunk-level MAE: {chunk_mae:.4f}\n")
        f.write(f"Chunk-level RMSE: {chunk_rmse:.4f}\n")
        f.write(f"Subject-level MAE: {subj_mae:.4f}\n")
        f.write(f"Subject-level RMSE: {subj_rmse:.4f}\n")


def process_dataset(
    dataset_name: str,
    samples,
    cache: FeatureCache,
    perm_repeats: int,
):
    spec = DATASET_SPECS[dataset_name]
    label = spec["label"]
    output_dir = spec["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    ds_samples = [s for s in samples if s.dataset == dataset_name]
    feats, labels, severities, subject_ids = load_cached_features_with_metadata(ds_samples, cache)

    if len(labels) == 0:
        print(f"[{label}] No cached features found. Skipping.")
        return

    n_subj = len(set(subject_ids))
    print(
        f"[{label}] {len(labels)} samples, {n_subj} subjects, "
        f"PD={int(labels.sum())}, HC={int(len(labels) - labels.sum())}"
    )

    subj_df = _load_or_compute_subject_predictions(
        output_dir=output_dir,
        features=feats,
        labels=labels,
        subject_ids=subject_ids,
        classifier_type=spec["classifier_type"],
        pca_dim=spec["pca_dim"],
        aggregation=spec["aggregation"],
    )
    save_pd_vs_healthy_classification_plot(subj_df, output_dir, label)
    print(f"[{label}] Saved pd_vs_healthy_classification.png")

    model_pkg_path = output_dir / spec["model_file"]
    save_biomarker_outputs(
        features=feats,
        labels=labels,
        model_pkg_path=model_pkg_path,
        output_dir=output_dir,
        dataset_label=label,
        perm_repeats=perm_repeats,
    )
    print(f"[{label}] Saved biomarker_importance.png + interpretable biomarker outputs")

    save_severity_outputs(
        features=feats,
        labels=labels,
        severities=severities,
        subject_ids=subject_ids,
        output_dir=output_dir,
        dataset_label=label,
    )
    print(f"[{label}] Saved severity_scatter.png + severity regression outputs")


def main():
    parser = argparse.ArgumentParser(
        description="Generate missing final-model outputs for Italian and MDVR."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["italian_pvs", "mdvr_kcl"],
        choices=list(DATASET_SPECS.keys()),
        help="Datasets to process.",
    )
    parser.add_argument(
        "--perm-repeats",
        type=int,
        default=20,
        help="Permutation repeats for biomarker importance.",
    )
    args = parser.parse_args()

    sns.set_theme(style="whitegrid")

    config = get_config()
    cache = FeatureCache(config.data.cache_dir)

    print("Scanning datasets...")
    all_samples = scan_all_datasets(config.data.data_dir, segment=True)

    for ds in args.datasets:
        process_dataset(ds, all_samples, cache, perm_repeats=args.perm_repeats)

    print("Done.")


if __name__ == "__main__":
    main()
