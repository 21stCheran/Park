"""
Data Loading and Preprocessing Pipeline
========================================
Supports multiple datasets:
  - MDVR-KCL: reading + spontaneous speech, clinical labels
  - UCI Early Biomarkers: pre-extracted speech features from reading + monologue
  - Figshare: sustained "AH" vowels, PD vs HC
  - Oxford (Max Little): pre-extracted acoustic features (CSV)
  - Italian PVS: sustained vowels, reading, DDK from 65 Italian speakers
  - mPower: sustained vowel recordings from Sage Bionetworks (thousands of subjects)

Also provides data augmentation (speed perturbation, SpecAugment),
audio segmentation (chunking long recordings), and
leave-one-subject-out cross-validation.
"""

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy import signal
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader

from .config import AudioConfig, DataConfig, PipelineConfig


# ---------------------------------------------------------------------------
# Label Parsing
# ---------------------------------------------------------------------------

@dataclass
class SampleMetadata:
    """Parsed metadata for a single audio recording."""
    file_path: Path
    subject_id: str
    health_status: str       # "hc" or "pd"
    is_pd: bool
    hoehn_yahr: float        # 0-5 severity scale
    updrs_ii_5: float        # Speech self-assessment score
    updrs_iii_18: float      # Speech clinical rating
    speech_task: str          # "reading", "spontaneous", "sustained_vowel", etc.
    dataset: str = "mdvr_kcl"  # Source dataset identifier
    chunk_idx: int = -1       # -1 = full recording, 0+ = chunk index
    chunk_start: float = 0.0  # Start time in seconds (for segmented samples)
    chunk_end: float = 0.0    # End time in seconds (for segmented samples)


# ---------------------------------------------------------------------------
# MDVR-KCL Parser
# ---------------------------------------------------------------------------

def parse_mdvr_kcl_filename(file_path: Path) -> Optional[SampleMetadata]:
    """Parse MDVR-KCL filenames like ID00_hc_0_0_0.wav or ID22hc_0_0_0.wav."""
    stem = file_path.stem
    match = re.match(
        r'^(ID\d+)[_]?(hc|pd)[_](\d+)[_](\d+)[_](\d+)$',
        stem, re.IGNORECASE,
    )
    if not match:
        return None

    subject_id = match.group(1)
    health_status = match.group(2).lower()

    speech_task = "unknown"
    grandparent_name = file_path.parent.parent.name.lower()
    if "read" in grandparent_name:
        speech_task = "reading"
    elif "spon" in grandparent_name or "dialogue" in grandparent_name:
        speech_task = "spontaneous"

    return SampleMetadata(
        file_path=file_path,
        subject_id=subject_id,
        health_status=health_status,
        is_pd=(health_status == "pd"),
        hoehn_yahr=float(match.group(3)),
        updrs_ii_5=float(match.group(4)),
        updrs_iii_18=float(match.group(5)),
        speech_task=speech_task,
        dataset="mdvr_kcl",
    )


# ---------------------------------------------------------------------------
# Figshare Parser (sustained "AH" vowels)
# ---------------------------------------------------------------------------

def scan_figshare(data_dir: Path) -> List[SampleMetadata]:
    """
    Scan figshare dataset: data_dir should contain HC_AH/ and PD_AH/ folders.
    Filenames like AH_114S_UUID.wav (HC) or AH_545622718-UUID.wav (PD).
    """
    samples = []
    for label_dir, is_pd in [("HC_AH", False), ("PD_AH", True)]:
        folder = data_dir / label_dir
        if not folder.exists():
            continue
        for wav_file in sorted(folder.glob("*.wav")):
            # Use the short identifier from filename as subject_id
            stem = wav_file.stem
            # Extract the subject identifier portion (between AH_ and the UUID)
            parts = stem.split("_", 2)
            subject_id = f"fig_{parts[1]}" if len(parts) >= 2 else f"fig_{stem}"

            samples.append(SampleMetadata(
                file_path=wav_file,
                subject_id=subject_id,
                health_status="pd" if is_pd else "hc",
                is_pd=is_pd,
                hoehn_yahr=2.0 if is_pd else 0.0,  # Default; no clinical scores
                updrs_ii_5=0.0,
                updrs_iii_18=0.0,
                speech_task="sustained_vowel",
                dataset="figshare",
            ))
    return samples


# ---------------------------------------------------------------------------
# Italian Parkinson's Voice and Speech (ItalianPVS) Parser
# ---------------------------------------------------------------------------

def scan_italian_pvs(data_dir: Path) -> List[SampleMetadata]:
    """
    Scan the Italian Parkinson's Voice and Speech dataset.

    Expected structure (from IEEE DataPort):
        data_dir/italian_pvs/
            15 Young Healthy Control/
                <Subject Name>/   (e.g. "Alberto R")
                    B1*.wav, B2*.wav   (reading passages)
                    D1*.wav, D2*.wav   (DDK)
                    PR1*.wav           (phrase reading)
                    FB1*.wav           (phonetically balanced)
                    VA1*.wav, VA2*.wav (vowel /a/)
                    VE1*.wav, ...      (vowel /e/, /i/, /o/, /u/)
            22 Elderly Healthy Control/
                <Subject Name>/ ...
            28 People with Parkinson's disease/
                1-5/
                    <Subject Name>/ ...
                6-10/ ...
                11-16/ ...
                17-28/ ...

    65 subjects total: 37 HC (15 young + 22 elderly), 28 PD.
    ~16 recordings per subject across speech tasks.
    """
    ipvs_dir = data_dir / "italian_pvs"
    if not ipvs_dir.exists():
        return []

    samples = []

    # Map file prefix to speech task
    _TASK_MAP = {
        "VA": "sustained_vowel", "VE": "sustained_vowel",
        "VI": "sustained_vowel", "VO": "sustained_vowel",
        "VU": "sustained_vowel",
        "B": "reading",          # B1, B2 = brano (reading passage)
        "PR": "reading",         # PR1 = phrase reading
        "FB": "reading",         # FB1 = phonetically balanced
        "D": "ddk",              # D1, D2 = diadochokinetic
    }

    def _infer_task(filename: str) -> str:
        stem = filename.upper()
        for prefix, task in _TASK_MAP.items():
            if stem.startswith(prefix) and len(stem) > len(prefix) and stem[len(prefix)].isdigit():
                return task
        return "unknown"

    # Group definitions: (folder name pattern, is_pd)
    group_dirs = [
        ("15 Young Healthy Control", False),
        ("22 Elderly Healthy Control", False),
        ("28 People with Parkinson's disease", True),
    ]

    for group_name, is_pd in group_dirs:
        group_path = ipvs_dir / group_name
        if not group_path.exists():
            continue

        # Collect all wav files recursively — subjects are identified by
        # their immediate parent folder (the folder named after them)
        for wav_file in sorted(group_path.rglob("*.wav")):
            # Subject ID = the folder directly containing the wav file
            subject_name = wav_file.parent.name
            # Skip if parent is a numbered range folder (PD subgroups)
            if re.match(r'^\d+-\d+$', subject_name):
                continue
            subject_id = f"ipvs_{subject_name.replace(' ', '_')}"

            speech_task = _infer_task(wav_file.stem)

            samples.append(SampleMetadata(
                file_path=wav_file,
                subject_id=subject_id,
                health_status="pd" if is_pd else "hc",
                is_pd=is_pd,
                hoehn_yahr=2.0 if is_pd else 0.0,
                updrs_ii_5=0.0,
                updrs_iii_18=0.0,
                speech_task=speech_task,
                dataset="italian_pvs",
            ))

    if samples:
        n_subjects = len(set(s.subject_id for s in samples))
        print(f"  ItalianPVS: {len(samples)} recordings from {n_subjects} subjects "
              f"({sum(s.is_pd for s in samples)} PD, "
              f"{sum(not s.is_pd for s in samples)} HC)")

    return samples


# ---------------------------------------------------------------------------
# mPower (Sage Bionetworks) Parser
# ---------------------------------------------------------------------------

def scan_mpower(data_dir: Path) -> List[SampleMetadata]:
    """
    Scan the mPower Parkinson's dataset (sustained vowel recordings).

    Expected structure after download from Synapse:
        data_dir/mpower/
            audio/          - .m4a or .wav voice recordings
            demographics.csv - participant metadata with healthCode, PD status
            voice_activity.csv - links recordings to participants

    mPower contains thousands of sustained vowel /a/ recordings (~10s each)
    from iPhone microphones. Quality varies; recordings are m4a format
    (convert to wav with ffmpeg before use).

    To download: register at synapse.org, access syn4993293,
    use synapse client to download voice activity data.
    """
    mpower_dir = data_dir / "mpower"
    if not mpower_dir.exists():
        return []

    samples = []
    audio_dir = mpower_dir / "audio"

    # Look for a metadata CSV that maps recordings to PD status
    meta_path = mpower_dir / "voice_activity.csv"
    if not meta_path.exists():
        # Try alternate metadata filenames
        for alt in ["metadata.csv", "demographics.csv", "participants.csv"]:
            alt_path = mpower_dir / alt
            if alt_path.exists():
                meta_path = alt_path
                break

    if meta_path.exists() and audio_dir.exists():
        try:
            meta_df = pd.read_csv(meta_path)
            # mPower typically has columns: healthCode, medTimepoint,
            # audio file reference, professional-diagnosis
            # Adapt column names based on what's available
            diag_col = None
            for col in meta_df.columns:
                if "diagnosis" in col.lower() or "professional" in col.lower():
                    diag_col = col
                    break

            if diag_col is None:
                print("  mPower: metadata found but no diagnosis column detected")
                return []

            id_col = None
            for col in meta_df.columns:
                if "healthcode" in col.lower() or "recordid" in col.lower():
                    id_col = col
                    break

            if id_col is None:
                id_col = meta_df.columns[0]

            for _, row in meta_df.iterrows():
                subject_id = f"mp_{row[id_col]}"
                is_pd = bool(row[diag_col])

                # Find matching audio file
                record_id = str(row.get("recordId", row[id_col]))
                audio_files = list(audio_dir.glob(f"*{record_id}*"))
                if not audio_files:
                    continue

                for audio_file in audio_files:
                    if audio_file.suffix.lower() in [".wav", ".m4a", ".mp3", ".flac"]:
                        samples.append(SampleMetadata(
                            file_path=audio_file,
                            subject_id=subject_id,
                            health_status="pd" if is_pd else "hc",
                            is_pd=is_pd,
                            hoehn_yahr=2.0 if is_pd else 0.0,
                            updrs_ii_5=0.0,
                            updrs_iii_18=0.0,
                            speech_task="sustained_vowel",
                            dataset="mpower",
                        ))
        except Exception as e:
            print(f"  mPower: error reading metadata: {e}")

    elif audio_dir.exists():
        # Fallback: if audio exists but no metadata, scan by folder structure
        # Expect: audio/PD/*.wav and audio/HC/*.wav
        for label_dir, is_pd in [("HC", False), ("PD", True)]:
            folder = audio_dir / label_dir
            if not folder.exists():
                continue
            for audio_file in sorted(folder.glob("*.wav")):
                samples.append(SampleMetadata(
                    file_path=audio_file,
                    subject_id=f"mp_{audio_file.stem}",
                    health_status="pd" if is_pd else "hc",
                    is_pd=is_pd,
                    hoehn_yahr=2.0 if is_pd else 0.0,
                    updrs_ii_5=0.0,
                    updrs_iii_18=0.0,
                    speech_task="sustained_vowel",
                    dataset="mpower",
                ))

    if samples:
        print(f"  mPower: {len(samples)} recordings "
              f"({sum(s.is_pd for s in samples)} PD, "
              f"{sum(not s.is_pd for s in samples)} HC)")

    return samples


# ---------------------------------------------------------------------------
# Segmented Scanning (chunk long recordings)
# ---------------------------------------------------------------------------

def scan_mdvr_segmented(
    data_dir: Path,
    chunk_duration: float = 15.0,
    chunk_overlap: float = 5.0,
    min_chunk_duration: float = 5.0,
) -> List[SampleMetadata]:
    """
    Scan MDVR-KCL dataset and create multiple chunks per recording.

    A 2-minute recording with 15s chunks and 5s overlap yields ~12 chunks.
    This multiplies the dataset from 73 to ~900+ samples while preserving
    subject-level integrity for proper train/test splitting.

    Args:
        chunk_duration: Length of each chunk in seconds
        chunk_overlap: Overlap between consecutive chunks in seconds
        min_chunk_duration: Minimum acceptable chunk length (skip shorter)
    """
    import librosa

    samples = []
    mdvr_dir = data_dir / "mdvr_kcl"
    if not mdvr_dir.exists():
        return samples

    hop = chunk_duration - chunk_overlap

    for wav_file in sorted(mdvr_dir.rglob("*.wav")):
        meta = parse_mdvr_kcl_filename(wav_file)
        if meta is None:
            continue

        try:
            total_duration = librosa.get_duration(path=str(wav_file))
        except Exception:
            continue

        # Create overlapping chunks
        chunk_idx = 0
        start = 0.0
        while start < total_duration:
            end = min(start + chunk_duration, total_duration)
            if end - start >= min_chunk_duration:
                chunk_meta = SampleMetadata(
                    file_path=meta.file_path,
                    subject_id=meta.subject_id,
                    health_status=meta.health_status,
                    is_pd=meta.is_pd,
                    hoehn_yahr=meta.hoehn_yahr,
                    updrs_ii_5=meta.updrs_ii_5,
                    updrs_iii_18=meta.updrs_iii_18,
                    speech_task=meta.speech_task,
                    dataset="mdvr_kcl",
                    chunk_idx=chunk_idx,
                    chunk_start=start,
                    chunk_end=end,
                )
                samples.append(chunk_meta)
                chunk_idx += 1
            start += hop

    return samples


# ---------------------------------------------------------------------------
# UCI Early Biomarkers Dataset
# ---------------------------------------------------------------------------

def load_uci_early_biomarkers(csv_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """
    Load the UCI Early Biomarkers of PD dataset.

    Contains pre-extracted speech features from 130 subjects:
    - 30 PD patients
    - 50 healthy controls (HC)
    - 50 REM Sleep Behavior Disorder (RBD) patients

    Features: 24 speech measures (12 from reading passage, 12 from monologue)
    including speech timing, pause patterns, respiration, and articulation.

    Returns:
        features: (N, 24) array of speech features
        labels: (N,) binary labels (0=HC, 1=PD)
        severities: (N,) Hoehn & Yahr scores
        subject_ids: list of participant codes
    """
    df = pd.read_csv(csv_path, skiprows=[0])

    # Parse participant codes
    codes = df.iloc[:, 0].astype(str)

    # Filter to PD and HC only (exclude RBD for binary classification)
    mask = codes.str.startswith('PD') | codes.str.startswith('HC')
    df_filtered = df[mask].copy()
    codes_filtered = codes[mask]

    # Labels
    labels = np.array([1 if c.startswith('PD') else 0 for c in codes_filtered], dtype=np.int64)

    # Hoehn & Yahr scores (column 12)
    hy_col = df_filtered.iloc[:, 12]
    severities = pd.to_numeric(hy_col, errors='coerce').fillna(0.0).values.astype(np.float32)

    # Speech features: columns 41-64 (12 reading + 12 monologue)
    speech_features = df_filtered.iloc[:, 41:65].apply(pd.to_numeric, errors='coerce').fillna(0.0)
    features = speech_features.values.astype(np.float32)

    subject_ids = list(codes_filtered)

    return features, labels, severities, subject_ids


# ---------------------------------------------------------------------------
# Oxford (Max Little) CSV Features
# ---------------------------------------------------------------------------

def load_oxford_features(csv_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load the Oxford Parkinson's dataset (pre-extracted acoustic features).
    Returns (features, labels) where features are already classical acoustic.
    197 instances, 23 features: jitter, shimmer, HNR, RPDE, DFA, spread, D2, PPE.
    """
    df = pd.read_csv(csv_path)
    feature_cols = [c for c in df.columns if c not in ("name", "status")]
    features = df[feature_cols].values.astype(np.float32)
    labels = df["status"].values.astype(np.int64)
    return features, labels


# ---------------------------------------------------------------------------
# Unified Dataset Scanner
# ---------------------------------------------------------------------------

def scan_all_datasets(
    data_dir: Path,
    segment: bool = False,
    chunk_duration: float = 15.0,
    chunk_overlap: float = 5.0,
) -> List[SampleMetadata]:
    """
    Scan all available datasets under data_dir.
    Returns combined sample list with dataset provenance tracked.

    Args:
        segment: If True, split long recordings into overlapping chunks
        chunk_duration: Chunk length in seconds (when segment=True)
        chunk_overlap: Overlap between chunks in seconds
    """
    all_samples = []

    # 1. MDVR-KCL
    if segment:
        all_samples.extend(scan_mdvr_segmented(
            data_dir, chunk_duration, chunk_overlap
        ))
    else:
        mdvr_dir = data_dir / "mdvr_kcl"
        if mdvr_dir.exists():
            for wav_file in sorted(mdvr_dir.rglob("*.wav")):
                meta = parse_mdvr_kcl_filename(wav_file)
                if meta is not None:
                    all_samples.append(meta)

    # 2. Figshare (sustained vowels - separate task type for multi-modal experiments)
    fig_dir = data_dir / "figshare"
    if fig_dir.exists():
        all_samples.extend(scan_figshare(fig_dir))

    # 3. Italian Parkinson's Voice and Speech (if downloaded)
    all_samples.extend(scan_italian_pvs(data_dir))

    # 4. mPower (if downloaded)
    all_samples.extend(scan_mpower(data_dir))

    return all_samples


def scan_dataset(data_dir: Path) -> List[SampleMetadata]:
    """Scan for MDVR-KCL WAV files (backward compatible)."""
    samples = []
    for wav_file in sorted(data_dir.rglob("*.wav")):
        meta = parse_mdvr_kcl_filename(wav_file)
        if meta is not None:
            samples.append(meta)
    return samples


# ---------------------------------------------------------------------------
# Audio Preprocessing
# ---------------------------------------------------------------------------

def load_and_preprocess(
    file_path: Path,
    config: AudioConfig,
    offset: float = 0.0,
    duration: float = None,
) -> Optional[np.ndarray]:
    """
    Load an audio file and apply the preprocessing pipeline:
    1. Load and resample to target sample rate
    2. Convert to mono
    3. Apply pre-emphasis filter
    4. Normalize amplitude
    5. Apply simple noise reduction (spectral gating)
    6. Trim silence from edges
    7. Validate duration bounds

    Args:
        offset: Start time in seconds (for loading chunks)
        duration: Duration in seconds (None = load to end)

    Returns None if the audio fails quality checks.
    """
    try:
        audio, sr = librosa.load(
            str(file_path),
            sr=config.sample_rate,
            mono=True,
            offset=offset,
            duration=duration,
        )
    except Exception:
        return None

    # Pre-emphasis: boost high frequencies to counteract natural roll-off
    # y[n] = x[n] - alpha * x[n-1]
    if config.pre_emphasis > 0:
        audio = np.append(audio[0], audio[1:] - config.pre_emphasis * audio[:-1])

    # Peak normalization
    if config.normalize:
        peak = np.max(np.abs(audio))
        if peak > 0:
            audio = audio / peak

    # Simple noise reduction via spectral gating
    if config.noise_reduce:
        audio = _spectral_gate_denoise(audio, config.sample_rate)

    # Trim leading/trailing silence
    audio, _ = librosa.effects.trim(audio, top_db=30)

    # Duration check
    duration = len(audio) / config.sample_rate
    if duration < config.min_duration or duration > config.max_duration:
        return None

    return audio


def _spectral_gate_denoise(
    audio: np.ndarray,
    sr: int,
    noise_clip_sec: float = 0.5,
    threshold_factor: float = 1.5,
) -> np.ndarray:
    """
    Simple spectral gating noise reduction.

    Uses the first `noise_clip_sec` of audio to estimate noise floor,
    then gates frequencies below `threshold_factor` * noise_floor.
    """
    n_fft = 2048
    hop = 512

    stft = librosa.stft(audio, n_fft=n_fft, hop_length=hop)
    magnitude = np.abs(stft)
    phase = np.angle(stft)

    # Estimate noise from first portion of audio
    noise_frames = int(noise_clip_sec * sr / hop)
    noise_frames = min(noise_frames, magnitude.shape[1])
    if noise_frames < 1:
        return audio

    noise_profile = np.mean(magnitude[:, :noise_frames], axis=1, keepdims=True)

    # Apply gate: zero out bins below threshold
    mask = magnitude > (noise_profile * threshold_factor)
    magnitude_clean = magnitude * mask

    # Reconstruct
    stft_clean = magnitude_clean * np.exp(1j * phase)
    audio_clean = librosa.istft(stft_clean, hop_length=hop, length=len(audio))

    return audio_clean


# ---------------------------------------------------------------------------
# Data Augmentation (inspired by SJTU repo)
# ---------------------------------------------------------------------------

def augment_speed(audio: np.ndarray, sr: int, factor: float) -> np.ndarray:
    """
    Speed perturbation: stretch/compress audio tempo.
    factor > 1.0 = faster, < 1.0 = slower.
    Like SoX tempo adjustment from the SJTU pipeline.
    """
    return librosa.effects.time_stretch(audio, rate=factor)


def augment_specmask(
    audio: np.ndarray,
    sr: int,
    n_freq_masks: int = 2,
    n_time_masks: int = 2,
    freq_mask_width: int = 10,
    time_mask_width: int = 20,
) -> np.ndarray:
    """
    SpecAugment-style masking: zero out random frequency and time bands.
    Applied in STFT domain, then reconstructed.
    From the SJTU pipeline (frequency masking + time masking).
    """
    n_fft = 2048
    hop = 512
    stft = librosa.stft(audio, n_fft=n_fft, hop_length=hop)
    mag = np.abs(stft)
    phase = np.angle(stft)

    n_freq, n_time = mag.shape

    # Frequency masks
    for _ in range(n_freq_masks):
        f_start = np.random.randint(0, max(1, n_freq - freq_mask_width))
        mag[f_start:f_start + freq_mask_width, :] = 0

    # Time masks
    for _ in range(n_time_masks):
        t_start = np.random.randint(0, max(1, n_time - time_mask_width))
        mag[:, t_start:t_start + time_mask_width] = 0

    stft_masked = mag * np.exp(1j * phase)
    return librosa.istft(stft_masked, hop_length=hop, length=len(audio))


def create_augmented_samples(
    audio: np.ndarray,
    sr: int,
    speed_factors: list = None,
    max_aug_seconds: float = 30.0,
) -> List[np.ndarray]:
    """
    Generate augmented versions of an audio clip.
    Returns list of augmented waveforms (does NOT include original).
    For long audio, truncates before speed perturbation (which is O(n^2)).
    """
    if speed_factors is None:
        speed_factors = [0.9, 1.1]

    # Truncate for speed perturbation to avoid very long processing
    max_samples = int(max_aug_seconds * sr)
    aug_audio = audio[:max_samples] if len(audio) > max_samples else audio

    augmented = []
    for factor in speed_factors:
        aug = augment_speed(aug_audio, sr, factor)
        augmented.append(aug)

    # SpecAugment on full audio (fast — just masks STFT bins)
    augmented.append(augment_specmask(audio, sr))

    return augmented


# ---------------------------------------------------------------------------
# Subject-Level Augmentation (creates "virtual subjects")
# ---------------------------------------------------------------------------

def augment_pitch_shift_fast(audio: np.ndarray, sr: int, n_steps: float) -> np.ndarray:
    """
    Fast pitch shift via FFT-based resampling (scipy).
    Changes pitch by resampling to a shorter/longer length, then padding/truncating.
    ~200x faster than librosa.effects.pitch_shift.
    """
    from scipy.signal import resample as scipy_resample
    factor = 2 ** (n_steps / 12.0)
    new_len = int(len(audio) / factor)
    shifted = scipy_resample(audio, new_len)
    if len(shifted) > len(audio):
        shifted = shifted[:len(audio)]
    elif len(shifted) < len(audio):
        shifted = np.pad(shifted, (0, len(audio) - len(shifted)))
    return shifted.astype(np.float32)


def augment_add_noise(audio: np.ndarray, snr_db: float = 20.0) -> np.ndarray:
    """Add white Gaussian noise at a given SNR."""
    rms_signal = np.sqrt(np.mean(audio ** 2))
    if rms_signal < 1e-8:
        return audio
    rms_noise = rms_signal / (10 ** (snr_db / 20))
    noise = np.random.RandomState(42).normal(0, rms_noise, len(audio))
    return (audio + noise).astype(np.float32)


def augment_formant_shift(audio: np.ndarray, sr: int, shift_factor: float = 1.1) -> np.ndarray:
    """
    Shift formants by resampling.
    shift_factor > 1.0 raises formants, < 1.0 lowers them.
    Simulates vocal tract length differences between speakers.
    """
    from scipy.signal import resample as scipy_resample
    new_len = int(len(audio) * shift_factor)
    resampled = scipy_resample(audio, new_len)
    if len(resampled) > len(audio):
        resampled = resampled[:len(audio)]
    elif len(resampled) < len(audio):
        resampled = np.pad(resampled, (0, len(audio) - len(resampled)))
    return resampled.astype(np.float32)


def augment_speed_simple(audio: np.ndarray, sr: int, factor: float) -> np.ndarray:
    """Fast speed change via resampling (changes pitch too, but that's fine for augmentation)."""
    target_len = int(len(audio) / factor)
    indices = np.linspace(0, len(audio) - 1, target_len)
    result = np.interp(indices, np.arange(len(audio)), audio)
    return result.astype(np.float32)


# Each "virtual subject" profile: a consistent set of transforms
# applied to ALL chunks of a real subject so the augmented subject
# sounds like a coherent different speaker.
# Using fast transforms only — no librosa.effects.pitch_shift.
SUBJECT_AUG_PROFILES = [
    {"name": "aug_pitch_up",   "fn": lambda a, sr: augment_pitch_shift_fast(a, sr, n_steps=1.5)},
    {"name": "aug_pitch_down", "fn": lambda a, sr: augment_pitch_shift_fast(a, sr, n_steps=-1.5)},
    {"name": "aug_noisy",      "fn": lambda a, sr: augment_add_noise(a, snr_db=18.0)},
    {"name": "aug_formant_up", "fn": lambda a, sr: augment_formant_shift(a, sr, shift_factor=1.12)},
    {"name": "aug_formant_dn", "fn": lambda a, sr: augment_formant_shift(a, sr, shift_factor=0.90)},
]


def get_parent_subject_id(subject_id: str) -> str:
    """Return the real (parent) subject ID for an augmented subject, or itself if real."""
    for profile in SUBJECT_AUG_PROFILES:
        suffix = f"_{profile['name']}"
        if subject_id.endswith(suffix):
            return subject_id[: -len(suffix)]
    return subject_id


def voice_activity_detection(
    audio: np.ndarray,
    sr: int,
    threshold: float = 0.02,
    frame_length: int = 1024,
    hop_length: int = 256,
) -> np.ndarray:
    """
    Simple energy-based voice activity detection.
    Returns a boolean mask at frame level indicating voiced regions.
    """
    energy = librosa.feature.rms(
        y=audio, frame_length=frame_length, hop_length=hop_length
    )[0]
    return energy > threshold


# ---------------------------------------------------------------------------
# Speech Task Segmentation
# ---------------------------------------------------------------------------

def segment_by_task(
    audio: np.ndarray,
    sr: int,
    speech_task: str,
) -> Dict[str, np.ndarray]:
    """
    Segment audio based on speech task type.

    For the MDVR-KCL dataset, files are already separated by task,
    so this mainly validates and chunks long recordings.

    For sustained vowels: extract the steady-state portion.
    For reading: keep the full recording.
    For DDK: detect repetitive patterns.
    For spontaneous: chunk into manageable segments.
    """
    segments = {}

    if speech_task == "sustained_vowel":
        # Extract the most stable middle 80% of the recording
        margin = int(len(audio) * 0.1)
        segments["sustained_vowel"] = audio[margin:-margin] if margin > 0 else audio

    elif speech_task == "reading":
        # Keep as-is; the full reading passage is the segment
        segments["reading"] = audio

    elif speech_task == "ddk":
        # DDK (diadochokinetic) tasks: rapid syllable repetition
        # Keep full recording — periodicity is a feature, not something to remove
        segments["ddk"] = audio

    elif speech_task == "spontaneous":
        # Chunk into 10-second windows with 2-second overlap
        chunk_len = 10 * sr
        hop = 8 * sr
        for i, start in enumerate(range(0, len(audio) - chunk_len + 1, hop)):
            segments[f"spontaneous_{i}"] = audio[start:start + chunk_len]
        if not segments:
            segments["spontaneous_0"] = audio

    else:
        segments["full"] = audio

    return segments


# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------

class PDSpeechDataset(Dataset):
    """
    PyTorch dataset for Parkinson's disease speech samples.

    Each item returns:
        - audio: preprocessed waveform as tensor
        - label: 0 (healthy) or 1 (PD)
        - severity: Hoehn & Yahr score (float)
        - metadata: dict with subject_id, speech_task, etc.
    """

    def __init__(
        self,
        samples: List[SampleMetadata],
        audio_config: AudioConfig,
        max_length: Optional[int] = None,
    ):
        self.samples = samples
        self.audio_config = audio_config
        self.max_length = max_length or int(audio_config.max_duration * audio_config.sample_rate)

        # Pre-validate: only keep samples whose audio loads successfully
        self._valid_indices = []
        for i, s in enumerate(samples):
            if s.file_path.exists():
                self._valid_indices.append(i)

    def __len__(self) -> int:
        return len(self._valid_indices)

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[self._valid_indices[idx]]

        audio = load_and_preprocess(sample.file_path, self.audio_config)
        if audio is None:
            # Return zeros if preprocessing fails (will be filtered in collate)
            audio = np.zeros(self.audio_config.sample_rate, dtype=np.float32)

        # Pad or truncate to fixed length
        if len(audio) > self.max_length:
            audio = audio[:self.max_length]
        elif len(audio) < self.max_length:
            audio = np.pad(audio, (0, self.max_length - len(audio)))

        return {
            "audio": torch.tensor(audio, dtype=torch.float32),
            "label": torch.tensor(1 if sample.is_pd else 0, dtype=torch.long),
            "severity": torch.tensor(sample.hoehn_yahr, dtype=torch.float32),
            "updrs_speech": torch.tensor(
                sample.updrs_iii_18, dtype=torch.float32
            ),
            "subject_id": sample.subject_id,
            "speech_task": sample.speech_task,
        }


# ---------------------------------------------------------------------------
# Data Splitting (subject-level to prevent leakage)
# ---------------------------------------------------------------------------

def create_splits(
    samples: List[SampleMetadata],
    config: DataConfig,
) -> Tuple[List[SampleMetadata], List[SampleMetadata], List[SampleMetadata]]:
    """
    Split data into train/val/test sets at the SUBJECT level.

    This is critical: if the same subject appears in both train and test,
    the model may learn to recognize the person rather than the disease.
    """
    # Group by subject
    subjects = {}
    for s in samples:
        subjects.setdefault(s.subject_id, []).append(s)

    subject_ids = list(subjects.keys())
    subject_labels = [
        1 if any(s.is_pd for s in subjects[sid]) else 0
        for sid in subject_ids
    ]

    # First split: train+val vs test
    train_val_ids, test_ids = train_test_split(
        subject_ids,
        test_size=config.test_size,
        stratify=subject_labels,
        random_state=config.random_seed,
    )

    # Second split: train vs val
    train_val_labels = [
        1 if any(s.is_pd for s in subjects[sid]) else 0
        for sid in train_val_ids
    ]
    relative_val = config.val_size / (1 - config.test_size)
    train_ids, val_ids = train_test_split(
        train_val_ids,
        test_size=relative_val,
        stratify=train_val_labels,
        random_state=config.random_seed,
    )

    # Flatten back to sample lists
    train_set = [s for sid in train_ids for s in subjects[sid]]
    val_set = [s for sid in val_ids for s in subjects[sid]]
    test_set = [s for sid in test_ids for s in subjects[sid]]

    return train_set, val_set, test_set


def create_dataloaders(
    config: PipelineConfig,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train/val/test DataLoaders from the configured dataset."""
    data_dir = config.data.mdvr_kcl_dir or config.data.data_dir
    samples = scan_dataset(data_dir)

    if not samples:
        raise FileNotFoundError(
            f"No valid WAV files found in {data_dir}. "
            "Please download the MDVR-KCL dataset and set data.mdvr_kcl_dir."
        )

    train_samples, val_samples, test_samples = create_splits(samples, config.data)

    max_len = int(config.audio.max_duration * config.audio.sample_rate)

    train_ds = PDSpeechDataset(train_samples, config.audio, max_len)
    val_ds = PDSpeechDataset(val_samples, config.audio, max_len)
    test_ds = PDSpeechDataset(test_samples, config.audio, max_len)

    train_loader = DataLoader(
        train_ds,
        batch_size=config.model.batch_size,
        shuffle=True,
        num_workers=config.data.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.model.batch_size,
        shuffle=False,
        num_workers=config.data.num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=config.model.batch_size,
        shuffle=False,
        num_workers=config.data.num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader, test_loader


# ---------------------------------------------------------------------------
# Leave-One-Subject-Out Cross-Validation
# ---------------------------------------------------------------------------

def loso_cv_splits(
    samples: List[SampleMetadata],
) -> List[Tuple[List[SampleMetadata], List[SampleMetadata]]]:
    """
    Generate Leave-One-Subject-Out CV folds.
    Each fold: one subject's samples = test, everything else = train.
    Returns list of (train_samples, test_samples) tuples.
    """
    subjects = {}
    for s in samples:
        subjects.setdefault(s.subject_id, []).append(s)

    folds = []
    for held_out_id in sorted(subjects.keys()):
        test_set = subjects[held_out_id]
        train_set = [s for sid, slist in subjects.items()
                     if sid != held_out_id for s in slist]
        folds.append((train_set, test_set))

    return folds
