"""
Classical Acoustic Feature Extraction
======================================
Extracts traditional speech/voice features that have been extensively
studied in Parkinson's disease research:

- **MFCC**: Mel-Frequency Cepstral Coefficients capture the spectral envelope
  of speech, reflecting vocal tract shape during articulation.

- **Jitter**: Cycle-to-cycle variation in fundamental frequency (pitch).
  PD patients often show elevated jitter due to impaired laryngeal control.

- **Shimmer**: Cycle-to-cycle variation in amplitude.
  Elevated in PD due to incomplete vocal fold closure.

- **HNR**: Harmonics-to-Noise Ratio measures voice quality.
  Lower HNR in PD indicates breathier, noisier voice.

- **Formants**: Resonant frequencies of the vocal tract (F1-F5).
  Reduced formant spacing in PD reflects imprecise articulation.

- **Prosody**: Pitch range, speech rate, intensity variation.
  PD often causes monotone speech (reduced pitch/intensity range).

Uses Praat via parselmouth for pitch perturbation measures,
and librosa for spectral features.
"""

from typing import Dict, Optional

import librosa
import numpy as np
import parselmouth
from parselmouth.praat import call

from ..config import ClassicalFeatureConfig


class ClassicalFeatureExtractor:
    """Extract classical acoustic features from a speech waveform."""

    def __init__(self, config: ClassicalFeatureConfig, sample_rate: int = 16000):
        self.config = config
        self.sr = sample_rate

    def extract(self, audio: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Extract all classical features from a waveform.

        Returns a dict mapping feature names to numpy arrays.
        The final feature vector is also stored under the key "all".
        """
        features = {}

        # 1. MFCC features (spectral envelope)
        features["mfcc"] = self._extract_mfcc(audio)

        # 2. Perturbation features via Praat (jitter, shimmer, HNR)
        perturbation = self._extract_perturbation(audio)
        features.update(perturbation)

        # 3. Formant features
        features["formants"] = self._extract_formants(audio)

        # 4. Prosody features
        features["prosody"] = self._extract_prosody(audio)

        # 5. Spectral features (centroid, bandwidth, rolloff)
        features["spectral"] = self._extract_spectral(audio)

        # Concatenate all into a single feature vector
        all_features = []
        for key in ["mfcc", "jitter", "shimmer", "hnr",
                     "formants", "prosody", "spectral"]:
            val = features.get(key)
            if val is not None:
                if isinstance(val, (float, int)):
                    all_features.append(np.array([val]))
                else:
                    all_features.append(np.atleast_1d(val))

        features["all"] = np.concatenate(all_features).astype(np.float32)
        return features

    # ------------------------------------------------------------------
    # MFCC: Mel-Frequency Cepstral Coefficients
    # ------------------------------------------------------------------

    def _extract_mfcc(self, audio: np.ndarray) -> np.ndarray:
        """
        Extract MFCCs and optionally their first and second derivatives.

        MFCCs capture the spectral shape of speech. The deltas capture
        how that shape changes over time (important for articulation).

        With 13 MFCCs + 13 deltas + 13 delta-deltas = 39 features.
        We take the mean and std over time -> 78 values.
        """
        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=self.sr,
            n_mfcc=self.config.n_mfcc,
            n_fft=self.config.n_fft,
            hop_length=self.config.hop_length,
            win_length=self.config.win_length,
        )

        feature_list = [mfcc]

        if self.config.include_delta:
            delta = librosa.feature.delta(mfcc)
            delta2 = librosa.feature.delta(mfcc, order=2)
            feature_list.extend([delta, delta2])

        # Stack: shape (n_features, n_frames)
        all_mfcc = np.vstack(feature_list)

        # Summarize over time: mean and std of each coefficient
        mean = np.mean(all_mfcc, axis=1)
        std = np.std(all_mfcc, axis=1)

        return np.concatenate([mean, std]).astype(np.float32)

    # ------------------------------------------------------------------
    # Perturbation measures via Praat
    # ------------------------------------------------------------------

    def _extract_perturbation(self, audio: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Extract jitter, shimmer, and HNR using Praat.

        Jitter = pitch period variation (vocal fold regularity)
        Shimmer = amplitude variation (vocal fold closure quality)
        HNR = ratio of periodic to aperiodic energy (breathiness)
        """
        snd = parselmouth.Sound(audio, sampling_frequency=self.sr)

        # Create pitch object for period-based measures
        pitch = call(snd, "To Pitch", 0.0, self.config.f0_min, self.config.f0_max)
        point_process = call(
            snd, "To PointProcess (periodic, cc)",
            self.config.f0_min, self.config.f0_max,
        )

        # --- Jitter variants ---
        jitter_local = self._safe_call(
            point_process, "Get jitter (local)",
            0.0, 0.0, 0.0001, 0.02, 1.3,
        )
        jitter_rap = self._safe_call(
            point_process, "Get jitter (rap)",
            0.0, 0.0, 0.0001, 0.02, 1.3,
        )
        jitter_ppq5 = self._safe_call(
            point_process, "Get jitter (ppq5)",
            0.0, 0.0, 0.0001, 0.02, 1.3,
        )

        # --- Shimmer variants ---
        shimmer_local = self._safe_call(
            [snd, point_process], "Get shimmer (local)",
            0.0, 0.0, 0.0001, 0.02, 1.3, 1.6,
        )
        shimmer_apq3 = self._safe_call(
            [snd, point_process], "Get shimmer (apq3)",
            0.0, 0.0, 0.0001, 0.02, 1.3, 1.6,
        )
        shimmer_apq5 = self._safe_call(
            [snd, point_process], "Get shimmer (apq5)",
            0.0, 0.0, 0.0001, 0.02, 1.3, 1.6,
        )

        # --- HNR ---
        harmonicity = call(snd, "To Harmonicity (cc)", 0.01, self.config.f0_min, 0.1, 1.0)
        hnr = call(harmonicity, "Get mean", 0, 0)
        if np.isnan(hnr):
            hnr = 0.0

        return {
            "jitter": np.array([jitter_local, jitter_rap, jitter_ppq5], dtype=np.float32),
            "shimmer": np.array([shimmer_local, shimmer_apq3, shimmer_apq5], dtype=np.float32),
            "hnr": np.array([hnr], dtype=np.float32),
        }

    @staticmethod
    def _safe_call(obj, method, *args) -> float:
        """Call a Praat function, returning 0.0 on failure."""
        try:
            if isinstance(obj, list):
                result = call(obj, method, *args)
            else:
                result = call(obj, method, *args)
            return 0.0 if np.isnan(result) else float(result)
        except Exception:
            return 0.0

    # ------------------------------------------------------------------
    # Formant extraction
    # ------------------------------------------------------------------

    def _extract_formants(self, audio: np.ndarray) -> np.ndarray:
        """
        Extract formant frequencies (F1-F5) and their bandwidths.

        Formants are the resonant frequencies of the vocal tract.
        In PD, reduced articulatory precision leads to:
        - Compressed vowel space (F1/F2 less differentiated)
        - Higher formant bandwidths (less precise resonance)
        """
        snd = parselmouth.Sound(audio, sampling_frequency=self.sr)
        formant_obj = call(
            snd, "To Formant (burg)",
            0.0,                           # time step (auto)
            self.config.max_formant,       # max number of formants
            self.config.formant_ceiling,   # max frequency
            0.025,                         # window length
            50.0,                          # pre-emphasis from
        )

        formant_values = []
        for fi in range(1, self.config.max_formant + 1):
            # Get mean formant frequency and bandwidth
            freq = call(formant_obj, "Get mean", fi, 0, 0, "hertz")
            bw = call(formant_obj, "Get bandwidth at time", fi, 0.5 * len(audio) / self.sr, "hertz", "Linear")

            formant_values.append(0.0 if np.isnan(freq) else freq)
            formant_values.append(0.0 if np.isnan(bw) else bw)

        return np.array(formant_values, dtype=np.float32)

    # ------------------------------------------------------------------
    # Prosody features
    # ------------------------------------------------------------------

    def _extract_prosody(self, audio: np.ndarray) -> np.ndarray:
        """
        Extract prosodic features: pitch statistics, intensity, and speech rate.

        PD speech is often characterized by:
        - Monopitch: reduced F0 range and variation
        - Monoloudness: reduced intensity variation
        - Altered speech rate (can be faster or slower)
        """
        snd = parselmouth.Sound(audio, sampling_frequency=self.sr)

        # Pitch statistics
        pitch = call(snd, "To Pitch", 0.0, self.config.f0_min, self.config.f0_max)
        f0_mean = call(pitch, "Get mean", 0, 0, "hertz")
        f0_std = call(pitch, "Get standard deviation", 0, 0, "hertz")
        f0_min = call(pitch, "Get minimum", 0, 0, "hertz", "Parabolic")
        f0_max = call(pitch, "Get maximum", 0, 0, "hertz", "Parabolic")

        # Intensity statistics
        intensity = call(snd, "To Intensity", 75, 0.0, "yes")
        int_mean = call(intensity, "Get mean", 0, 0, "energy")
        int_std = call(intensity, "Get standard deviation", 0, 0)

        # Replace NaN with 0
        values = [f0_mean, f0_std, f0_min, f0_max, int_mean, int_std]
        values = [0.0 if np.isnan(v) else v for v in values]

        return np.array(values, dtype=np.float32)

    # ------------------------------------------------------------------
    # Spectral features
    # ------------------------------------------------------------------

    def _extract_spectral(self, audio: np.ndarray) -> np.ndarray:
        """
        Extract spectral shape features.

        - Spectral centroid: "brightness" of the sound
        - Spectral bandwidth: spread of energy
        - Spectral rolloff: frequency below which 85% of energy lies
        - Spectral flatness: tonality vs noise-like quality
        """
        centroid = librosa.feature.spectral_centroid(
            y=audio, sr=self.sr, hop_length=self.config.hop_length
        )
        bandwidth = librosa.feature.spectral_bandwidth(
            y=audio, sr=self.sr, hop_length=self.config.hop_length
        )
        rolloff = librosa.feature.spectral_rolloff(
            y=audio, sr=self.sr, hop_length=self.config.hop_length
        )
        flatness = librosa.feature.spectral_flatness(
            y=audio, hop_length=self.config.hop_length
        )

        features = []
        for feat in [centroid, bandwidth, rolloff, flatness]:
            features.extend([np.mean(feat), np.std(feat)])

        return np.array(features, dtype=np.float32)
