"""
Articulatory Timing Feature Extraction
=======================================
Captures temporal characteristics of speech that reflect motor control.

Parkinson's disease affects the basal ganglia, which plays a critical role
in timing and sequencing of movements — including the rapid, coordinated
movements required for speech. This manifests as:

- **Abnormal pause patterns**: Longer, more frequent, and inappropriately
  placed pauses (reflecting planning/execution deficits)

- **Altered phoneme duration**: Vowels may be shortened; consonants may
  be imprecise (articulatory undershoot)

- **Changed syllable rate**: Can be abnormally fast (festinating speech)
  or slow, and more variable than healthy speakers

- **Rhythm disturbances**: Loss of normal speech rhythm (dysprosody),
  measured via Pairwise Variability Index and rhythm metrics
"""

from typing import Dict

import librosa
import numpy as np
from scipy import signal as scipy_signal

from ..config import ArticulatoryConfig


class ArticulatoryFeatureExtractor:
    """Extract articulatory timing features from speech audio."""

    def __init__(self, config: ArticulatoryConfig, sample_rate: int = 16000):
        self.config = config
        self.sr = sample_rate

    def extract(self, audio: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Extract all articulatory timing features.

        Returns dict with individual feature groups and concatenated "all" vector.
        """
        features = {}

        # 1. Pause pattern analysis
        features["pause"] = self._extract_pause_features(audio)

        # 2. Syllable rate and regularity
        features["syllable"] = self._extract_syllable_features(audio)

        # 3. Rhythm metrics
        features["rhythm"] = self._extract_rhythm_features(audio)

        # Concatenate all
        features["all"] = np.concatenate([
            features["pause"],
            features["syllable"],
            features["rhythm"],
        ]).astype(np.float32)

        return features

    # ------------------------------------------------------------------
    # Pause Analysis
    # ------------------------------------------------------------------

    def _extract_pause_features(self, audio: np.ndarray) -> np.ndarray:
        """
        Analyze pause patterns in the speech signal.

        Pauses are detected as regions where the energy drops below a
        threshold. We extract statistics about pause duration and frequency.

        PD-relevant: patients often show more frequent and longer pauses,
        including inappropriate pauses mid-word or mid-phrase.
        """
        # Compute frame-level energy in dB
        frame_length = int(0.025 * self.sr)  # 25ms frames
        hop_length = int(0.010 * self.sr)    # 10ms hop

        energy = librosa.feature.rms(
            y=audio, frame_length=frame_length, hop_length=hop_length
        )[0]

        # Convert to dB
        energy_db = librosa.amplitude_to_db(energy, ref=np.max)

        # Identify silent frames
        is_silent = energy_db < self.config.silence_threshold_db

        # Find pause regions (consecutive silent frames)
        pauses = self._find_regions(is_silent, min_length=int(
            self.config.min_pause_duration / (hop_length / self.sr)
        ))

        # Convert pause lengths from frames to seconds
        frame_dur = hop_length / self.sr
        pause_durations = np.array([p[1] - p[0] for p in pauses]) * frame_dur
        total_duration = len(audio) / self.sr

        if len(pause_durations) == 0:
            return np.zeros(5, dtype=np.float32)

        return np.array([
            len(pause_durations),                         # Number of pauses
            np.mean(pause_durations),                     # Mean pause duration
            np.std(pause_durations),                      # Std of pause duration
            np.max(pause_durations),                      # Max pause duration
            np.sum(pause_durations) / total_duration,     # Pause-to-speech ratio
        ], dtype=np.float32)

    # ------------------------------------------------------------------
    # Syllable Rate
    # ------------------------------------------------------------------

    def _extract_syllable_features(self, audio: np.ndarray) -> np.ndarray:
        """
        Estimate syllable rate and regularity.

        Syllables are detected as energy peaks in the amplitude envelope.
        The rate and regularity of these peaks reflect motor speech timing.

        PD-relevant: syllable rate may be abnormally fast (festination)
        or slow, and the regularity (coefficient of variation) is typically
        higher in PD patients.
        """
        # Compute amplitude envelope
        analytic = scipy_signal.hilbert(audio)
        envelope = np.abs(analytic)

        # Smooth with low-pass filter (~10 Hz cutoff for syllable rate)
        nyquist = self.sr / 2
        cutoff = min(10.0 / nyquist, 0.99)
        b, a = scipy_signal.butter(4, cutoff, btype='low')
        envelope_smooth = scipy_signal.filtfilt(b, a, envelope)

        # Find peaks (syllable nuclei)
        min_distance = int(0.1 * self.sr)  # Minimum 100ms between syllables
        peaks, properties = scipy_signal.find_peaks(
            envelope_smooth,
            distance=min_distance,
            height=self.config.syllable_energy_threshold * np.max(envelope_smooth),
        )

        total_duration = len(audio) / self.sr

        if len(peaks) < 2:
            return np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)

        # Inter-syllable intervals
        intervals = np.diff(peaks) / self.sr  # Convert to seconds

        syllable_rate = len(peaks) / total_duration  # Syllables per second
        interval_mean = np.mean(intervals)
        interval_cv = np.std(intervals) / np.mean(intervals) if np.mean(intervals) > 0 else 0

        return np.array([
            syllable_rate,        # Syllables per second
            interval_mean,        # Mean inter-syllable interval
            interval_cv,          # Coefficient of variation (regularity)
            np.std(intervals),    # Absolute variability of timing
        ], dtype=np.float32)

    # ------------------------------------------------------------------
    # Rhythm Metrics
    # ------------------------------------------------------------------

    def _extract_rhythm_features(self, audio: np.ndarray) -> np.ndarray:
        """
        Extract speech rhythm metrics.

        Uses the Pairwise Variability Index (PVI) and related measures
        that quantify rhythmic patterns in speech. These capture the
        alternation between stressed and unstressed syllables.

        PD-relevant: loss of natural rhythm (dysprosody) is a hallmark
        of parkinsonian speech, reflecting impaired motor timing.
        """
        # Compute energy contour
        frame_length = int(0.025 * self.sr)
        hop_length = int(0.010 * self.sr)

        energy = librosa.feature.rms(
            y=audio, frame_length=frame_length, hop_length=hop_length
        )[0]

        energy_db = librosa.amplitude_to_db(energy + 1e-10, ref=np.max)

        # Classify frames as voiced/unvoiced based on energy
        threshold = np.mean(energy_db) - np.std(energy_db)
        is_voiced = energy_db > threshold

        # Find voiced and unvoiced intervals
        voiced_regions = self._find_regions(is_voiced, min_length=3)
        unvoiced_regions = self._find_regions(~is_voiced, min_length=2)

        frame_dur = hop_length / self.sr
        voiced_durations = np.array([r[1] - r[0] for r in voiced_regions]) * frame_dur
        unvoiced_durations = np.array([r[1] - r[0] for r in unvoiced_regions]) * frame_dur

        # nPVI: normalized Pairwise Variability Index for vowel intervals
        npvi_v = self._compute_npvi(voiced_durations)

        # rPVI: raw Pairwise Variability Index for consonant intervals
        rpvi_c = self._compute_rpvi(unvoiced_durations)

        # VarcoV: variation coefficient of voiced interval durations
        varco_v = (np.std(voiced_durations) / np.mean(voiced_durations) * 100
                   if len(voiced_durations) > 0 and np.mean(voiced_durations) > 0 else 0.0)

        return np.array([npvi_v, rpvi_c, varco_v], dtype=np.float32)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _find_regions(
        mask: np.ndarray,
        min_length: int = 1,
    ) -> list:
        """Find contiguous True regions in a boolean mask."""
        regions = []
        in_region = False
        start = 0

        for i, val in enumerate(mask):
            if val and not in_region:
                start = i
                in_region = True
            elif not val and in_region:
                if i - start >= min_length:
                    regions.append((start, i))
                in_region = False

        if in_region and len(mask) - start >= min_length:
            regions.append((start, len(mask)))

        return regions

    @staticmethod
    def _compute_npvi(durations: np.ndarray) -> float:
        """
        Normalized Pairwise Variability Index.

        Measures the degree of variation between successive interval durations,
        normalized by their mean. Higher nPVI = more variable rhythm.
        """
        if len(durations) < 2:
            return 0.0

        diffs = []
        for i in range(len(durations) - 1):
            mean_pair = (durations[i] + durations[i + 1]) / 2
            if mean_pair > 0:
                diffs.append(abs(durations[i] - durations[i + 1]) / mean_pair)

        return np.mean(diffs) * 100 if diffs else 0.0

    @staticmethod
    def _compute_rpvi(durations: np.ndarray) -> float:
        """
        Raw Pairwise Variability Index.

        Like nPVI but without normalization. Captures absolute timing variation.
        """
        if len(durations) < 2:
            return 0.0
        return np.mean(np.abs(np.diff(durations)))
