"""
Multi-Scale Feature Fusion
===========================
Combines features from all four extraction branches into a unified
representation using attention-based fusion.

**Why fusion matters:**
Each feature branch captures a different aspect of speech:
- Classical features: well-understood acoustic biomarkers
- Embeddings: deep patterns learned from massive data
- Articulatory: motor timing deficits
- Glottal: laryngeal control issues

No single branch tells the full story. Fusion lets the model learn
which features are most important for each individual patient and
weight them accordingly.

**Attention-based fusion:**
Instead of simply concatenating all features (which treats them
equally), attention-based fusion learns to dynamically weight each
branch. For some patients, jitter/shimmer may be the strongest signal;
for others, timing abnormalities dominate. Attention adapts.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BranchProjector(nn.Module):
    """
    Projects features from one branch into a shared embedding space.

    Each branch produces features of different dimensions and scales.
    This module normalizes them into a common representation space
    so they can be meaningfully compared and combined.
    """

    def __init__(self, input_dim: int, output_dim: int, dropout: float = 0.5):
        super().__init__()
        # Simplified single-layer projection for small datasets
        self.projector = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projector(x)


class CrossBranchAttention(nn.Module):
    """
    Multi-head attention across feature branches.

    Treats each branch's projected features as a "token" and applies
    self-attention to learn inter-branch relationships. For example,
    the model might learn that when classical jitter is high, the
    glottal features become more important for accurate classification.
    """

    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, num_branches, dim)
        Returns:
            Attended features: (batch, num_branches, dim)
        """
        # Self-attention across branches
        attended, attention_weights = self.attention(x, x, x)
        x = self.norm(x + attended)

        # Feed-forward
        x = self.norm2(x + self.ffn(x))

        return x


class MultiScaleFeatureFusion(nn.Module):
    """
    Attention-based multi-scale feature fusion module.

    Architecture:
    1. Project each branch into shared space (BranchProjector)
    2. Apply cross-branch attention (CrossBranchAttention)
    3. Compute branch importance weights via learned gating
    4. Weighted sum -> fused representation

    The gating mechanism outputs a scalar weight for each branch,
    allowing interpretability: we can inspect which branches the
    model relies on most for its predictions.
    """

    def __init__(
        self,
        classical_dim: int,
        embedding_dim: int,
        articulatory_dim: int,
        glottal_dim: int,
        hidden_dim: int = 256,
        num_heads: int = 4,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_branches = 4

        # Project each branch to shared dimensionality
        self.projectors = nn.ModuleDict({
            "classical": BranchProjector(classical_dim, hidden_dim, dropout),
            "embedding": BranchProjector(embedding_dim, hidden_dim, dropout),
            "articulatory": BranchProjector(articulatory_dim, hidden_dim, dropout),
            "glottal": BranchProjector(glottal_dim, hidden_dim, dropout),
        })

        # Cross-branch attention
        self.cross_attention = CrossBranchAttention(
            dim=hidden_dim, num_heads=num_heads, dropout=dropout
        )

        # Branch importance gating
        self.gate_linear = nn.Linear(hidden_dim * self.num_branches, self.num_branches)
        self.gate_temperature = 1.0  # Lower temperature allows more differentiation
        
        # Small random init instead of zeros - allows learning from start
        nn.init.normal_(self.gate_linear.weight, std=0.02)
        nn.init.zeros_(self.gate_linear.bias)

        # Final output projection
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

    def forward(
        self,
        classical: torch.Tensor,
        embedding: torch.Tensor,
        articulatory: torch.Tensor,
        glottal: torch.Tensor,
    ) -> tuple:
        """
        Fuse features from all branches.

        Args:
            classical:    (batch, classical_dim)
            embedding:    (batch, embedding_dim)
            articulatory: (batch, articulatory_dim)
            glottal:      (batch, glottal_dim)

        Returns:
            fused: (batch, hidden_dim) - fused representation
            branch_weights: (batch, 4) - importance weight per branch
        """
        # 1. Project each branch
        proj_classical = self.projectors["classical"](classical)
        proj_embedding = self.projectors["embedding"](embedding)
        proj_articulatory = self.projectors["articulatory"](articulatory)
        proj_glottal = self.projectors["glottal"](glottal)

        # 2. Stack into (batch, 4, hidden_dim) for attention
        stacked = torch.stack(
            [proj_classical, proj_embedding, proj_articulatory, proj_glottal],
            dim=1,
        )

        # 3. Cross-branch attention
        attended = self.cross_attention(stacked)  # (batch, 4, hidden_dim)

        # 4. Compute branch importance via gating (temperature-scaled softmax)
        flat = attended.reshape(-1, self.num_branches * self.hidden_dim)
        gate_logits = self.gate_linear(flat) / self.gate_temperature
        branch_weights = F.softmax(gate_logits, dim=-1)  # (batch, 4)

        # 5. Weighted combination
        weighted = attended * branch_weights.unsqueeze(-1)  # (batch, 4, hidden_dim)
        fused = weighted.sum(dim=1)  # (batch, hidden_dim)

        # 6. Output projection
        fused = self.output_proj(fused)

        return fused, branch_weights
