"""
Data loading for the Italian Parkinson's Voice and Speech (Italian PVS) dataset.

Provides:
  - Dataset scanning (subjects, recordings, labels)
  - Audio preprocessing (resample, denoise, normalize, trim silence)
  - Audio segmentation into fixed-length chunks
  - Subject-level data augmentation (pitch / formant / additive noise)
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import librosa
import numpy as np

from .config import AudioConfig


@dataclass
class SampleMetadata:
    """Metadata for a single audio recording or chunk."""
    file_path: Path
    subject_id: str
    health_status: str        # "hc" or "pd"
    is_pd: bool
    hoehn_yahr: float         # 0-5 severity scale (defaults to 2.0 for PD, 0.0 for HC)
    speech_task: str          # "reading", "ddk", "sustained_vowel"
    dataset: str = "italian_pvs"
    chunk_idx: int = -1       # -1 = full recording, 0+ = chunk index
    chunk_start: float = 0.0
    chunk_end: float = 0.0


# ---------------------------------------------------------------------------
# Italian PVS scanner
# ---------------------------------------------------------------------------

# File-prefix → speech task map for Italian PVS recordings
_TASK_MAP = {
    "VA": "sustained_vowel", "VE": "sustained_vowel",
    "VI": "sustained_vowel", "VO": "sustained_vowel",
    "VU": "sustained_vowel",
    "B":  "reading",   # B1, B2 = brano (reading passage)
    "PR": "reading",   # PR1 = phrase reading
    "FB": "reading",   # FB1 = phonetically balanced
    "D":  "ddk",       # D1, D2 = diadochokinetic (rapid /pa-ta-ka/ etc.)
}


def _infer_task(filename: str) -> str:
    stem = filename.upper()
    for prefix, task in _TASK_MAP.items():
        if (
            stem.startswith(prefix)
            and len(stem) > len(prefix)
            and stem[len(prefix)].isdigit()
        ):
            return task
    return "unknown"


def scan_italian_pvs(data_dir: Path) -> List[SampleMetadata]:
    """
    Scan the Italian Parkinson's Voice and Speech dataset.

    Expected structure (from IEEE DataPort):
        data_dir/italian_pvs/
            15 Young Healthy Control/<Subject Name>/B*.wav, D*.wav, V*.wav, ...
            22 Elderly Healthy Control/<Subject Name>/...
            28 People with Parkinson's disease/<bin>/<Subject Name>/...

    65 subjects total, ~16 recordings each across reading, DDK, sustained vowels.
    """
    ipvs_dir = data_dir / "italian_pvs"
    if not ipvs_dir.exists():
        return []

    samples: List[SampleMetadata] = []

    group_dirs = [
        ("15 Young Healthy Control", False),
        ("22 Elderly Healthy Control", False),
        ("28 People with Parkinson's disease", True),
    ]

    for group_name, is_pd in group_dirs:
        group_path = ipvs_dir / group_name
        if not group_path.exists():
            continue

        for wav_file in sorted(group_path.rglob("*.wav")):
            subject_name = wav_file.parent.name
            # Skip numeric range folders ("1-5", "6-10", ...) used to bin PD subjects
            if re.match(r"^\d+-\d+$", subject_name):
                continue
            subject_id = f"ipvs_{subject_name.replace(' ', '_')}"
            speech_task = _infer_task(wav_file.stem)

            samples.append(SampleMetadata(
                file_path=wav_file,
                subject_id=subject_id,
                health_status="pd" if is_pd else "hc",
                is_pd=is_pd,
                hoehn_yahr=2.0 if is_pd else 0.0,
                speech_task=speech_task,
            ))

    return samples


def scan_italian_pvs_segmented(
    data_dir: Path,
    chunk_duration: float = 15.0,
    chunk_overlap: float = 5.0,
    min_chunk_duration: float = 5.0,
) -> List[SampleMetadata]:
    """
    Scan Italian PVS and split each recording into overlapping fixed-length chunks.

    Short recordings (< chunk_duration) are kept as a single chunk.
    """
    base = scan_italian_pvs(data_dir)
    if not base:
        return []

    segmented: List[SampleMetadata] = []
    hop = chunk_duration - chunk_overlap

    for s in base:
        try:
            wav_duration = librosa.get_duration(path=str(s.file_path))
        except Exception:
            continue

        if wav_duration < min_chunk_duration:
            continue

        if wav_duration <= chunk_duration:
            segmented.append(SampleMetadata(
                file_path=s.file_path,
                subject_id=s.subject_id,
                health_status=s.health_status,
                is_pd=s.is_pd,
                hoehn_yahr=s.hoehn_yahr,
                speech_task=s.speech_task,
                chunk_idx=0,
                chunk_start=0.0,
                chunk_end=float(wav_duration),
            ))
            continue

        chunk_idx = 0
        start = 0.0
        while start + min_chunk_duration <= wav_duration:
            end = min(start + chunk_duration, wav_duration)
            if end - start < min_chunk_duration:
                break
            segmented.append(SampleMetadata(
                file_path=s.file_path,
                subject_id=s.subject_id,
                health_status=s.health_status,
                is_pd=s.is_pd,
                hoehn_yahr=s.hoehn_yahr,
                speech_task=s.speech_task,
                chunk_idx=chunk_idx,
                chunk_start=float(start),
                chunk_end=float(end),
            ))
            chunk_idx += 1
            start += hop

    return segmented


# ---------------------------------------------------------------------------
# Audio preprocessing
# ---------------------------------------------------------------------------

def _spectral_gate_denoise(
    audio: np.ndarray,
    sr: int,
    noise_clip_sec: float = 0.5,
    threshold_factor: float = 1.5,
) -> np.ndarray:
    """Simple spectral gating: estimate noise from the first 0.5s, gate quiet bins."""
    n_fft = 2048
    hop = 512

    stft = librosa.stft(audio, n_fft=n_fft, hop_length=hop)
    magnitude = np.abs(stft)
    phase = np.angle(stft)

    noise_frames = int(noise_clip_sec * sr / hop)
    noise_frames = min(noise_frames, magnitude.shape[1])
    if noise_frames < 1:
        return audio

    noise_profile = np.mean(magnitude[:, :noise_frames], axis=1, keepdims=True)
    mask = magnitude > (noise_profile * threshold_factor)
    magnitude_clean = magnitude * mask
    stft_clean = magnitude_clean * np.exp(1j * phase)
    return librosa.istft(stft_clean, hop_length=hop, length=len(audio))


def load_and_preprocess(
    file_path: Path,
    config: AudioConfig,
    offset: float = 0.0,
    duration: Optional[float] = None,
) -> Optional[np.ndarray]:
    """
    Load an audio file, resample, pre-emphasize, normalize, denoise, and trim silence.

    Returns None if the audio fails quality checks (too short / too long).
    """
    try:
        audio, _ = librosa.load(
            str(file_path),
            sr=config.sample_rate,
            mono=True,
            offset=offset,
            duration=duration,
        )
    except Exception:
        return None

    if config.pre_emphasis > 0:
        audio = np.append(audio[0], audio[1:] - config.pre_emphasis * audio[:-1])

    if config.normalize:
        peak = np.max(np.abs(audio))
        if peak > 0:
            audio = audio / peak

    if config.noise_reduce:
        audio = _spectral_gate_denoise(audio, config.sample_rate)

    audio, _ = librosa.effects.trim(audio, top_db=30)

    secs = len(audio) / config.sample_rate
    if secs < config.min_duration or secs > config.max_duration:
        return None

    return audio


# ---------------------------------------------------------------------------
# Subject-level augmentation (creates "virtual subjects")
# ---------------------------------------------------------------------------

def augment_pitch_shift_fast(audio: np.ndarray, sr: int, n_steps: float) -> np.ndarray:
    """Fast pitch shift via FFT-based resampling."""
    from scipy.signal import resample as scipy_resample
    factor = 2 ** (n_steps / 12.0)
    new_len = max(1, int(len(audio) / factor))
    shifted = scipy_resample(audio, new_len)
    if len(shifted) > len(audio):
        shifted = shifted[:len(audio)]
    elif len(shifted) < len(audio):
        shifted = np.pad(shifted, (0, len(audio) - len(shifted)))
    return shifted.astype(np.float32)


def augment_add_noise(audio: np.ndarray, snr_db: float = 20.0) -> np.ndarray:
    """Add white Gaussian noise at the given signal-to-noise ratio."""
    rms_signal = np.sqrt(np.mean(audio ** 2))
    if rms_signal < 1e-8:
        return audio
    rms_noise = rms_signal / (10 ** (snr_db / 20))
    noise = np.random.RandomState(42).normal(0, rms_noise, len(audio))
    return (audio + noise).astype(np.float32)


def augment_formant_shift(audio: np.ndarray, sr: int, shift_factor: float = 1.1) -> np.ndarray:
    """Shift formants by resampling to a different length and re-padding."""
    from scipy.signal import resample as scipy_resample
    new_len = max(1, int(len(audio) * shift_factor))
    resampled = scipy_resample(audio, new_len)
    if len(resampled) > len(audio):
        resampled = resampled[:len(audio)]
    elif len(resampled) < len(audio):
        resampled = np.pad(resampled, (0, len(audio) - len(resampled)))
    return resampled.astype(np.float32)


# Each profile is applied consistently to all chunks of a real subject so
# the augmented "virtual subject" sounds like a coherent different speaker.
SUBJECT_AUG_PROFILES = [
    {"name": "aug_pitch_up",   "fn": lambda a, sr: augment_pitch_shift_fast(a, sr, n_steps=1.5)},
    {"name": "aug_pitch_down", "fn": lambda a, sr: augment_pitch_shift_fast(a, sr, n_steps=-1.5)},
    {"name": "aug_noisy",      "fn": lambda a, sr: augment_add_noise(a, snr_db=18.0)},
    {"name": "aug_formant_up", "fn": lambda a, sr: augment_formant_shift(a, sr, shift_factor=1.12)},
    {"name": "aug_formant_dn", "fn": lambda a, sr: augment_formant_shift(a, sr, shift_factor=0.90)},
]


def get_parent_subject_id(subject_id: str) -> str:
    """Strip an augmentation suffix from a subject id; real subjects return unchanged."""
    for profile in SUBJECT_AUG_PROFILES:
        suffix = f"_{profile['name']}"
        if subject_id.endswith(suffix):
            return subject_id[: -len(suffix)]
    return subject_id
