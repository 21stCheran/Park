"""
Utility functions for the PD speech detection pipeline.
"""

import random
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int = 42):
    """Set random seed for reproducibility across all libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(preferred: str = "cuda") -> str:
    """Get the best available device."""
    if preferred == "cuda" and torch.cuda.is_available():
        return "cuda"
    elif preferred == "mps" and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def count_parameters(model: torch.nn.Module) -> int:
    """Count trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_model_summary(model: torch.nn.Module):
    """Print a summary of model architecture and parameter counts."""
    total = count_parameters(model)
    print(f"\nModel: {model.__class__.__name__}")
    print(f"Total trainable parameters: {total:,}")
    print("-" * 50)
    for name, module in model.named_children():
        params = sum(p.numel() for p in module.parameters() if p.requires_grad)
        print(f"  {name:30s} {params:>10,} params")
    print("-" * 50)
