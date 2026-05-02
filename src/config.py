"""
Centralised configuration for the Italian PVS Parkinson's detection pipeline.

All hyperparameters live here so experiments are reproducible and a single
edit propagates through feature extraction, audio preprocessing, and the
classifier.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class AudioConfig:
    """Audio loading and preprocessing parameters."""
    sample_rate: int = 16000          # 16 kHz is standard for speech models
    min_duration: float = 1.0         # Reject clips shorter than this (seconds)
    max_duration: float = 300.0       # Reject clips longer than this (seconds)
    noise_reduce: bool = True         # Apply spectral-gating noise reduction
    normalize: bool = True            # Peak-normalize amplitude
    pre_emphasis: float = 0.97        # Pre-emphasis filter coefficient


@dataclass
class ClassicalFeatureConfig:
    """Classical acoustic feature extraction parameters."""
    n_mfcc: int = 13                  # MFCC coefficients (delta and delta-delta added)
    n_fft: int = 512
    hop_length: int = 160             # 10 ms hop @ 16 kHz
    win_length: int = 400             # 25 ms window @ 16 kHz
    include_delta: bool = True

    f0_min: float = 75.0              # Pitch search lower bound (Hz)
    f0_max: float = 500.0             # Pitch search upper bound (Hz)

    max_formant: int = 5              # Number of formants to extract
    formant_ceiling: float = 5500.0   # Max formant frequency (Hz)

    jitter_period_floor: float = 0.0001
    shimmer_period_floor: float = 0.0001


@dataclass
class EmbeddingConfig:
    """wav2vec2 self-supervised speech embedding parameters."""
    model_name: str = "facebook/wav2vec2-base-960h"
    layer: int = -1                   # Transformer layer to extract (-1 = last)
    pooling: str = "mean"             # Pool frame-level embeddings: mean, max, attention
    max_length_sec: float = 30.0
    embedding_dim: int = 768


@dataclass
class ArticulatoryConfig:
    """Articulatory timing feature parameters."""
    silence_threshold_db: float = -40.0
    min_pause_duration: float = 0.15
    syllable_energy_threshold: float = 0.1


@dataclass
class GlottalConfig:
    """Glottal and breath feature parameters."""
    glottal_frame_length: float = 0.025   # 25 ms analysis frame
    glottal_hop_length: float = 0.010     # 10 ms hop
    tremor_freq_range: tuple = (3.0, 12.0)  # Tremor frequency band (Hz)


@dataclass
class DataConfig:
    """Filesystem paths and segmentation defaults."""
    data_dir: Path = Path("data")
    cache_dir: Path = Path("cache")
    output_dir: Path = Path("outputs")

    chunk_duration: float = 15.0
    chunk_overlap: float = 5.0
    min_chunk_duration: float = 5.0

    random_seed: int = 42


@dataclass
class PipelineConfig:
    """Top-level config grouping all sub-configs."""
    audio: AudioConfig = field(default_factory=AudioConfig)
    classical: ClassicalFeatureConfig = field(default_factory=ClassicalFeatureConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    articulatory: ArticulatoryConfig = field(default_factory=ArticulatoryConfig)
    glottal: GlottalConfig = field(default_factory=GlottalConfig)
    data: DataConfig = field(default_factory=DataConfig)
    device: str = "cuda"  # Falls back to CPU automatically if CUDA is unavailable


def get_config() -> PipelineConfig:
    """Return the default pipeline configuration."""
    return PipelineConfig()
