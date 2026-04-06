"""
Multi-Task Learning Model
==========================
A single model that simultaneously performs three tasks:

1. **PD vs Healthy Classification** (primary task)
   Binary classification — is this speaker a PD patient or healthy?

2. **Severity Score Regression** (auxiliary task)
   Predict the Hoehn & Yahr severity stage (0-5 continuous scale).
   This acts as a regularizer: it forces the model to learn a meaningful
   ordering of disease severity, not just a binary boundary.

3. **Explainable Biomarker Ranking** (interpretability task)
   Rank which feature branches contribute most to the prediction.
   This uses the branch weights from the fusion module plus a
   learned importance estimator to produce interpretable outputs.

**Why multi-task?**
- Shared representations improve generalization on small datasets
- Severity regression prevents the classifier from overfitting to
  easy cases while ignoring subtle early-stage PD
- Biomarker ranking provides clinical interpretability, which is
  essential for medical applications
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .fusion import MultiScaleFeatureFusion


class ClassificationHead(nn.Module):
    """Binary classifier: PD vs Healthy."""

    def __init__(self, input_dim: int, hidden_dim: int = 32, dropout: float = 0.6):
        super().__init__()
        # VERY simple: just one linear layer with dropout
        # For tiny datasets, simpler is better
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(input_dim, 2),  # Direct to 2 classes
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


class SeverityHead(nn.Module):
    """Regression head for Hoehn & Yahr severity score prediction."""

    def __init__(self, input_dim: int, hidden_dim: int = 32, dropout: float = 0.5):
        super().__init__()
        # Simplified for small dataset
        self.head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),  # Bounded to [0, 1], then scale
        )
        self.max_severity = 5.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x) * self.max_severity


class BiomarkerRankingHead(nn.Module):
    """
    Produces interpretable biomarker importance scores.

    The importance is derived directly from the fusion attention weights,
    NOT from a separate learned network. This ensures the importance
    reflects actual model behavior rather than a learned approximation.

    Branch indices:
        0 = Classical Acoustic
        1 = Self-Supervised Embeddings
        2 = Articulatory Timing
        3 = Glottal/Breath
    """

    def __init__(self, input_dim: int, num_branches: int = 4, temperature: float = 2.0):
        super().__init__()
        self.num_branches = num_branches
        # No learnable parameters - importance comes from branch_weights directly

    def forward(
        self,
        fused_features: torch.Tensor,
        branch_weights: torch.Tensor,
    ) -> torch.Tensor:
        # Return the fusion attention weights directly as importance
        # These ARE the model's learned importance weights
        return branch_weights


class MultiTaskPDModel(nn.Module):
    """
    Complete multi-task model for Parkinson's disease speech analysis.

    Input: four feature vectors (one per extraction branch)
    Output: classification logits, severity score, biomarker importance

    Architecture follows the professor's pipeline:
        Features -> Fusion -> Multi-Task Heads -> Interpretable Output
    """

    def __init__(
        self,
        classical_dim: int = 88,
        embedding_dim: int = 768,
        articulatory_dim: int = 12,
        glottal_dim: int = 10,
        fusion_hidden: int = 256,
        fusion_heads: int = 4,
        dropout: float = 0.3,
    ):
        super().__init__()

        # Multi-scale feature fusion
        self.fusion = MultiScaleFeatureFusion(
            classical_dim=classical_dim,
            embedding_dim=embedding_dim,
            articulatory_dim=articulatory_dim,
            glottal_dim=glottal_dim,
            hidden_dim=fusion_hidden,
            num_heads=fusion_heads,
            dropout=dropout,
        )

        # Task-specific heads
        self.classifier = ClassificationHead(fusion_hidden, dropout=dropout)
        self.severity_regressor = SeverityHead(fusion_hidden, dropout=dropout)
        self.biomarker_ranker = BiomarkerRankingHead(fusion_hidden)

    def forward(
        self,
        classical: torch.Tensor,
        embedding: torch.Tensor,
        articulatory: torch.Tensor,
        glottal: torch.Tensor,
    ) -> dict:
        """
        Forward pass through the complete model.

        Returns dict with:
            - "logits": (batch, 2) classification logits
            - "severity": (batch, 1) predicted H&Y score
            - "biomarker_importance": (batch, 4) branch importance scores
            - "branch_weights": (batch, 4) fusion attention weights
            - "fused_features": (batch, hidden_dim) for downstream analysis
        """
        # Fuse all feature branches
        fused, branch_weights = self.fusion(
            classical, embedding, articulatory, glottal
        )

        # Task 1: PD vs Healthy classification
        logits = self.classifier(fused)

        # Task 2: Severity regression
        severity = self.severity_regressor(fused)

        # Task 3: Biomarker importance ranking
        biomarker_importance = self.biomarker_ranker(fused, branch_weights)

        return {
            "logits": logits,
            "severity": severity,
            "biomarker_importance": biomarker_importance,
            "branch_weights": branch_weights,
            "fused_features": fused,
        }


class MultiTaskLoss(nn.Module):
    """
    Combined loss for multi-task training.

    Total loss = w1 * classification_loss + w2 * severity_loss

    The weights control the relative importance of each task.
    Classification is the primary objective, so it gets the highest weight.
    
    NOTE: Biomarker importance is computed via gradient-based attribution
    during evaluation, NOT learned - so there's no diversity loss.
    """

    def __init__(
        self,
        classification_weight: float = 1.0,
        severity_weight: float = 0.3,
        diversity_weight: float = 0.0,  # Kept for API compatibility but not used
        class_weights: torch.Tensor = None,
        label_smoothing: float = 0.05,  # Reduced - was too aggressive
        focal_gamma: float = 1.0,  # Reduced - was preventing learning
    ):
        super().__init__()
        self.w_cls = classification_weight
        self.w_sev = severity_weight
        self.class_weights = class_weights
        self.label_smoothing = label_smoothing
        
        # Use smooth L1 loss for severity (more robust to outliers)
        self.sev_loss = nn.SmoothL1Loss()

    def forward(
        self,
        outputs: dict,
        labels: torch.Tensor,
        severity_targets: torch.Tensor,
    ) -> dict:
        """
        Compute multi-task loss.

        Args:
            outputs: dict from MultiTaskPDModel.forward()
            labels: (batch,) binary labels (0=HC, 1=PD)
            severity_targets: (batch,) H&Y scores

        Returns:
            dict with total_loss and individual losses
        """
        # Classification loss (weighted cross-entropy with mild label smoothing)
        loss_cls = F.cross_entropy(
            outputs["logits"], labels, 
            weight=self.class_weights,
            label_smoothing=self.label_smoothing,
        )

        # Severity regression loss — only for PD samples
        pd_mask = labels == 1
        if pd_mask.any() and pd_mask.sum() > 1:
            loss_sev = self.sev_loss(
                outputs["severity"][pd_mask].squeeze(),
                severity_targets[pd_mask],
            )
        else:
            loss_sev = torch.tensor(0.0, device=labels.device)

        # Total weighted loss (no diversity loss - importance is MEASURED not learned)
        total_loss = self.w_cls * loss_cls + self.w_sev * loss_sev

        return {
            "total_loss": total_loss,
            "classification_loss": loss_cls,
            "severity_loss": loss_sev,
            "diversity_loss": torch.tensor(0.0, device=labels.device),  # For API compatibility
        }
