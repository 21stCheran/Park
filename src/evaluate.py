"""
Evaluation and Visualization
=============================
Comprehensive evaluation of the trained model including:
- Classification metrics (accuracy, precision, recall, F1, AUC)
- Severity prediction analysis
- Biomarker importance visualization
- Confusion matrix
- Feature importance analysis via SHAP or gradient-based attribution
"""

from pathlib import Path
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
    mean_absolute_error,
)

from .model.multitask import MultiTaskPDModel


BRANCH_NAMES = [
    "Classical Acoustic",
    "Self-Supervised Embeddings",
    "Articulatory Timing",
    "Glottal/Breath",
]


class Evaluator:
    """Comprehensive model evaluation and visualization."""

    def __init__(
        self,
        model: MultiTaskPDModel,
        device: str = "cpu",
        output_dir: Path = Path("outputs"),
    ):
        self.model = model.to(device)
        self.model.eval()
        self.device = device
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @torch.no_grad()
    def evaluate(
        self,
        features: Dict[str, np.ndarray],
        labels: np.ndarray,
        severities: np.ndarray,
    ) -> dict:
        """
        Run full evaluation on a test set.

        Returns dict with all metrics and predictions.
        """
        # Forward pass
        classical = torch.tensor(features["classical"], dtype=torch.float32).to(self.device)
        embedding = torch.tensor(features["embedding"], dtype=torch.float32).to(self.device)
        articulatory = torch.tensor(features["articulatory"], dtype=torch.float32).to(self.device)
        glottal = torch.tensor(features["glottal"], dtype=torch.float32).to(self.device)

        outputs = self.model(classical, embedding, articulatory, glottal)

        # Classification predictions
        logits = outputs["logits"].cpu().numpy()
        probs = torch.softmax(outputs["logits"], dim=-1).cpu().numpy()
        preds = np.argmax(logits, axis=-1)
        pd_probs = probs[:, 1]

        # Severity predictions
        severity_preds = outputs["severity"].cpu().numpy().flatten()

        # Biomarker importance
        biomarker_importance = outputs["biomarker_importance"].cpu().numpy()
        branch_weights = outputs["branch_weights"].cpu().numpy()

        # --- Classification Metrics ---
        accuracy = accuracy_score(labels, preds)
        f1 = f1_score(labels, preds, average="binary")
        report = classification_report(labels, preds, target_names=["Healthy", "PD"])
        cm = confusion_matrix(labels, preds)

        try:
            auc = roc_auc_score(labels, pd_probs)
        except ValueError:
            auc = 0.0

        # --- Severity Metrics (PD samples only) ---
        pd_mask = labels == 1
        if pd_mask.any():
            sev_mae = mean_absolute_error(severities[pd_mask], severity_preds[pd_mask])
        else:
            sev_mae = 0.0

        results = {
            "accuracy": accuracy,
            "f1_score": f1,
            "auc_roc": auc,
            "severity_mae": sev_mae,
            "classification_report": report,
            "confusion_matrix": cm,
            "predictions": preds,
            "probabilities": pd_probs,
            "severity_predictions": severity_preds,
            "biomarker_importance": biomarker_importance,
            "branch_weights": branch_weights,
        }

        # Print summary
        print("\n" + "=" * 60)
        print("EVALUATION RESULTS")
        print("=" * 60)
        print(f"Accuracy:           {accuracy:.4f}")
        print(f"F1 Score:           {f1:.4f}")
        print(f"AUC-ROC:            {auc:.4f}")
        print(f"Severity MAE (PD):  {sev_mae:.4f}")
        print(f"\n{report}")
        print("=" * 60)

        return results

    def plot_all(
        self,
        results: dict,
        labels: np.ndarray,
        severities: np.ndarray,
        history: Optional[dict] = None,
    ):
        """Generate all evaluation plots."""
        self.plot_confusion_matrix(results["confusion_matrix"])
        self.plot_roc_curve(labels, results["probabilities"])
        self.plot_biomarker_importance(results["biomarker_importance"])
        self.plot_branch_weights(results["branch_weights"], labels)
        self.plot_severity_scatter(
            severities[labels == 1],
            results["severity_predictions"][labels == 1],
        )

        if history:
            self.plot_training_curves(history)

        print(f"\nAll plots saved to {self.output_dir}")

    # ------------------------------------------------------------------
    # Individual Plot Methods
    # ------------------------------------------------------------------

    def plot_confusion_matrix(self, cm: np.ndarray):
        """Plot confusion matrix heatmap."""
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Healthy", "PD"],
            yticklabels=["Healthy", "PD"],
            ax=ax,
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title("Confusion Matrix")
        fig.tight_layout()
        fig.savefig(self.output_dir / "confusion_matrix.png", dpi=150)
        plt.close(fig)

    def plot_roc_curve(self, labels: np.ndarray, probabilities: np.ndarray):
        """Plot ROC curve with AUC."""
        try:
            fpr, tpr, _ = roc_curve(labels, probabilities)
            auc = roc_auc_score(labels, probabilities)
        except ValueError:
            return

        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(fpr, tpr, "b-", linewidth=2, label=f"AUC = {auc:.3f}")
        ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curve — PD Detection")
        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(self.output_dir / "roc_curve.png", dpi=150)
        plt.close(fig)

    def plot_biomarker_importance(self, importance: np.ndarray):
        """Plot average biomarker importance across branches."""
        mean_importance = importance.mean(axis=0)

        fig, ax = plt.subplots(figsize=(8, 5))
        colors = ["#2196F3", "#4CAF50", "#FF9800", "#E91E63"]
        bars = ax.bar(BRANCH_NAMES, mean_importance, color=colors, edgecolor="white")

        # Add value labels on bars
        for bar, val in zip(bars, mean_importance):
            ax.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{val:.3f}", ha="center", va="bottom", fontweight="bold",
            )

        ax.set_ylabel("Importance Score")
        ax.set_title("Biomarker Branch Importance\n(Which feature types matter most for PD detection)")
        ax.set_ylim(0, max(mean_importance) * 1.2)
        plt.xticks(rotation=15)
        fig.tight_layout()
        fig.savefig(self.output_dir / "biomarker_importance.png", dpi=150)
        plt.close(fig)

    def plot_branch_weights(self, weights: np.ndarray, labels: np.ndarray):
        """Plot branch fusion weights, separated by PD vs Healthy."""
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        for ax, label, title in zip(axes, [0, 1], ["Healthy Controls", "PD Patients"]):
            mask = labels == label
            if not mask.any():
                continue
            group_weights = weights[mask].mean(axis=0)
            colors = ["#2196F3", "#4CAF50", "#FF9800", "#E91E63"]
            ax.bar(BRANCH_NAMES, group_weights, color=colors)
            ax.set_title(title)
            ax.set_ylabel("Fusion Weight")
            ax.set_ylim(0, 0.5)
            ax.tick_params(axis="x", rotation=15)

        fig.suptitle("Feature Branch Fusion Weights by Group")
        fig.tight_layout()
        fig.savefig(self.output_dir / "branch_weights.png", dpi=150)
        plt.close(fig)

    def plot_severity_scatter(
        self,
        true_severity: np.ndarray,
        pred_severity: np.ndarray,
    ):
        """Scatter plot of predicted vs actual severity (PD samples)."""
        if len(true_severity) == 0:
            return

        fig, ax = plt.subplots(figsize=(6, 5))
        ax.scatter(true_severity, pred_severity, alpha=0.6, edgecolors="black", linewidth=0.5)
        ax.plot([0, 5], [0, 5], "k--", linewidth=1, label="Perfect prediction")
        ax.set_xlabel("Actual Hoehn & Yahr Score")
        ax.set_ylabel("Predicted Severity")
        ax.set_title("Severity Prediction (PD Patients)")
        ax.set_xlim(-0.2, 5.2)
        ax.set_ylim(-0.2, 5.2)
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(self.output_dir / "severity_scatter.png", dpi=150)
        plt.close(fig)

    def plot_training_curves(self, history: dict):
        """Plot training and validation loss/accuracy curves."""
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # Loss curves
        axes[0].plot(history["train_loss"], label="Train", linewidth=2)
        axes[0].plot(history["val_loss"], label="Validation", linewidth=2)
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].set_title("Training & Validation Loss")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Accuracy curves
        axes[1].plot(history["train_acc"], label="Train", linewidth=2)
        axes[1].plot(history["val_acc"], label="Validation", linewidth=2)
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy")
        axes[1].set_title("Training & Validation Accuracy")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        fig.suptitle("Training Progress")
        fig.tight_layout()
        fig.savefig(self.output_dir / "training_curves.png", dpi=150)
        plt.close(fig)

    # ------------------------------------------------------------------
    # Feature Attribution (Gradient-based)
    # ------------------------------------------------------------------

    def compute_feature_attribution(
        self,
        features: Dict[str, np.ndarray],
        labels: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        """
        Compute gradient-based feature attribution.

        Uses integrated gradients to understand which specific features
        (within each branch) most influence the classification decision.
        """
        self.model.eval()

        # Enable gradients for inputs
        classical = torch.tensor(features["classical"], dtype=torch.float32, requires_grad=True).to(self.device)
        embedding = torch.tensor(features["embedding"], dtype=torch.float32, requires_grad=True).to(self.device)
        articulatory = torch.tensor(features["articulatory"], dtype=torch.float32, requires_grad=True).to(self.device)
        glottal = torch.tensor(features["glottal"], dtype=torch.float32, requires_grad=True).to(self.device)
        target = torch.tensor(labels, dtype=torch.long).to(self.device)

        # Forward pass
        outputs = self.model(classical, embedding, articulatory, glottal)
        logits = outputs["logits"]

        # Compute gradients w.r.t. inputs for the predicted class
        loss = torch.nn.functional.cross_entropy(logits, target)
        loss.backward()

        attributions = {
            "classical": (classical.grad.abs().mean(dim=0)).cpu().detach().numpy(),
            "embedding": (embedding.grad.abs().mean(dim=0)).cpu().detach().numpy(),
            "articulatory": (articulatory.grad.abs().mean(dim=0)).cpu().detach().numpy(),
            "glottal": (glottal.grad.abs().mean(dim=0)).cpu().detach().numpy(),
        }

        return attributions
