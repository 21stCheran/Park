"""
Configuration for the Parkinson's Disease Speech Detection Pipeline.

All hyperparameters, paths, and feature settings are centralized here
so that experiments can be reproduced and modified easily.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


@dataclass
class AudioConfig:
    """Audio preprocessing parameters."""
    sample_rate: int = 16000           # Resample all audio to 16 kHz (standard for speech)
    min_duration: float = 1.0          # Minimum clip length in seconds
    max_duration: float = 300.0        # Maximum clip length in seconds
    noise_reduce: bool = True          # Apply noise reduction
    normalize: bool = True             # Peak-normalize audio
    pre_emphasis: float = 0.97         # Pre-emphasis filter coefficient
    vad_threshold: float = 0.02        # Voice activity detection energy threshold


@dataclass
class ClassicalFeatureConfig:
    """Classical acoustic feature extraction parameters."""
    # MFCC
    n_mfcc: int = 13                   # Number of MFCC coefficients
    n_fft: int = 512                   # FFT window size
    hop_length: int = 160              # 10ms hop at 16kHz
    win_length: int = 400              # 25ms window at 16kHz
    include_delta: bool = True         # Include delta and delta-delta MFCCs

    # Pitch / F0
    f0_min: float = 75.0               # Minimum expected F0 (Hz)
    f0_max: float = 500.0              # Maximum expected F0 (Hz)

    # Formants
    max_formant: int = 5               # Number of formants to extract
    formant_ceiling: float = 5500.0    # Max formant frequency (Hz)

    # Perturbation
    jitter_period_floor: float = 0.0001
    shimmer_period_floor: float = 0.0001


@dataclass
class EmbeddingConfig:
    """Self-supervised speech embedding parameters."""
    model_name: str = "facebook/wav2vec2-base-960h"  # Pre-trained model
    layer: int = -1                    # Which transformer layer to extract (-1 = last)
    pooling: str = "mean"              # How to pool frame-level embeddings: mean, max, attention
    max_length_sec: float = 30.0       # Process up to 30s chunks for embeddings
    embedding_dim: int = 768           # Output dimension of wav2vec2-base


@dataclass
class ArticulatoryConfig:
    """Articulatory timing feature parameters."""
    silence_threshold_db: float = -40.0   # Silence detection threshold
    min_pause_duration: float = 0.15      # Minimum pause length (seconds)
    syllable_energy_threshold: float = 0.1


@dataclass
class GlottalConfig:
    """Glottal and breath feature parameters."""
    glottal_frame_length: float = 0.025   # 25ms analysis frame
    glottal_hop_length: float = 0.010     # 10ms hop
    tremor_freq_range: tuple = (3.0, 12.0)  # Tremor frequency band (Hz)


@dataclass
class ModelConfig:
    """Model architecture parameters."""
    # Feature dimensions from each branch
    classical_dim: int = 109          # Total classical features
    embedding_dim: int = 768          # wav2vec2 embedding size
    articulatory_dim: int = 20        # Articulatory timing features (pause:5 + syllable:4 + rhythm:3 + respiratory:4 + unvoiced:4)
    glottal_dim: int = 10             # Glottal/breath features

    # Fusion - VERY SIMPLE for tiny dataset (37 subjects)
    fusion_hidden_dim: int = 64       # Minimal hidden size
    fusion_num_heads: int = 1         # Single attention head
    fusion_dropout: float = 0.6       # Heavy dropout for regularization

    # Multi-task heads
    classifier_hidden_dim: int = 32   # Minimal
    severity_hidden_dim: int = 16     # Minimal
    num_severity_levels: int = 5      # Hoehn & Yahr scale: 0-4

    # Training - conservative for tiny dataset
    learning_rate: float = 5e-5       # Very low LR
    weight_decay: float = 1e-2        # Strong L2 regularization
    batch_size: int = 8               # Small batch
    num_epochs: int = 100             # Enough epochs
    patience: int = 20                # Early stopping patience
    warmup_epochs: int = 5            # Short warmup
    classification_weight: float = 1.0
    severity_weight: float = 0.05     # Almost ignore severity
    diversity_weight: float = 0.0     # Not used
    label_smoothing: float = 0.2      # Heavy smoothing to prevent overconfidence
    focal_gamma: float = 0.0          # Not used


@dataclass
class DataConfig:
    """Dataset paths and split configuration."""
    data_dir: Path = Path("data")
    mdvr_kcl_dir: Optional[Path] = None    # MDVR-KCL dataset path
    cache_dir: Path = Path("cache")
    output_dir: Path = Path("outputs")

    test_size: float = 0.2
    val_size: float = 0.15
    random_seed: int = 42
    num_workers: int = 4

    # Speech task types to segment
    speech_tasks: List[str] = field(default_factory=lambda: [
        "sustained_vowel", "reading", "ddk", "spontaneous"
    ])


@dataclass
class PipelineConfig:
    """Top-level configuration combining all sub-configs."""
    audio: AudioConfig = field(default_factory=AudioConfig)
    classical: ClassicalFeatureConfig = field(default_factory=ClassicalFeatureConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    articulatory: ArticulatoryConfig = field(default_factory=ArticulatoryConfig)
    glottal: GlottalConfig = field(default_factory=GlottalConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    device: str = "cuda"  # Will fallback to cpu if unavailable


def get_config() -> PipelineConfig:
    """Return the default pipeline configuration."""
    return PipelineConfig()
