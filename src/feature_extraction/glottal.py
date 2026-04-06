"""
Glottal and Breath Instability Feature Extraction
===================================================
Captures features related to laryngeal function and respiratory control.

The glottis (vocal folds) is directly controlled by muscles that receive
signals from the basal ganglia — the brain region affected by Parkinson's.
This leads to measurable changes in:

- **Glottal flow**: The pattern of airflow through the vocal folds.
  PD causes incomplete closure, irregular vibration patterns.

- **Breathiness**: Increased noise component in the voice due to
  air leaking through incompletely closed vocal folds.

- **Tremor microbursts**: Small, rhythmic fluctuations in pitch and
  amplitude at 3-12 Hz, reflecting the characteristic PD tremor
  manifesting in the laryngeal muscles.
"""

from typing import Dict

import librosa
import numpy as np
from scipy import signal as scipy_signal

from ..config import GlottalConfig


class GlottalFeatureExtractor:
    """Extract glottal and breath instability features from speech."""

    def __init__(self, config: GlottalConfig, sample_rate: int = 16000):
        self.config = config
        self.sr = sample_rate

    def extract(self, audio: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Extract all glottal and breath features.

        Returns dict with individual feature groups and concatenated "all" vector.
        """
        features = {}

        # 1. Glottal flow parameters
        features["glottal_flow"] = self._extract_glottal_flow(audio)

        # 2. Breathiness measures
        features["breathiness"] = self._extract_breathiness(audio)

        # 3. Vocal tremor analysis
        features["tremor"] = self._extract_tremor(audio)

        # Concatenate all
        features["all"] = np.concatenate([
            features["glottal_flow"],
            features["breathiness"],
            features["tremor"],
        ]).astype(np.float32)

        return features

    # ------------------------------------------------------------------
    # Glottal Flow Estimation
    # ------------------------------------------------------------------

    def _extract_glottal_flow(self, audio: np.ndarray) -> np.ndarray:
        """
        Estimate glottal flow characteristics using inverse filtering.

        Inverse filtering removes the vocal tract's resonance effects
        to recover the glottal waveform. From this we extract:

        - Open Quotient (OQ): fraction of each cycle where glottis is open
          (higher in PD due to incomplete closure)
        - Speed Quotient (SQ): ratio of opening to closing phase
        - Closing-to-Opening ratio
        - Normalized Amplitude Quotient (NAQ)

        We use a simplified approach based on Linear Prediction (LP)
        inverse filtering.
        """
        frame_len = int(self.config.glottal_frame_length * self.sr)
        hop_len = int(self.config.glottal_hop_length * self.sr)

        # LP inverse filtering to estimate glottal source
        lp_order = int(2 + self.sr / 1000)  # Rule of thumb for LP order

        oq_values = []
        naq_values = []

        for start in range(0, len(audio) - frame_len, hop_len):
            frame = audio[start:start + frame_len]

            # Skip low-energy frames (unvoiced/silent)
            if np.max(np.abs(frame)) < 0.01:
                continue

            # Apply Hamming window
            frame_windowed = frame * np.hamming(len(frame))

            # LP analysis
            try:
                autocorr = np.correlate(frame_windowed, frame_windowed, mode='full')
                autocorr = autocorr[len(autocorr) // 2:]

                # Levinson-Durbin recursion for LP coefficients
                lp_coeffs = self._levinson_durbin(autocorr, lp_order)
                if lp_coeffs is None:
                    continue

                # Inverse filter: glottal source = signal * inverse(vocal tract)
                glottal = scipy_signal.lfilter(lp_coeffs, [1.0], frame)

                # Estimate open quotient from glottal waveform
                oq = self._estimate_open_quotient(glottal)
                naq = self._estimate_naq(glottal)

                if not np.isnan(oq):
                    oq_values.append(oq)
                if not np.isnan(naq):
                    naq_values.append(naq)

            except Exception:
                continue

        if not oq_values:
            return np.zeros(4, dtype=np.float32)

        oq_arr = np.array(oq_values)
        naq_arr = np.array(naq_values) if naq_values else np.array([0.0])

        return np.array([
            np.mean(oq_arr),     # Mean open quotient
            np.std(oq_arr),      # Variability of open quotient
            np.mean(naq_arr),    # Mean normalized amplitude quotient
            np.std(naq_arr),     # Variability of NAQ
        ], dtype=np.float32)

    # ------------------------------------------------------------------
    # Breathiness
    # ------------------------------------------------------------------

    def _extract_breathiness(self, audio: np.ndarray) -> np.ndarray:
        """
        Measure breathiness — the degree of aspiration noise in voice.

        Breathiness increases in PD because the vocal folds don't close
        completely during each vibration cycle, allowing turbulent airflow.

        We measure this via:
        - Spectral tilt: slope of the spectrum (steeper = breathier)
        - High-frequency energy ratio: proportion of energy above 4kHz
          (more high-freq noise = breathier)
        - Cepstral Peak Prominence (CPP): strength of the dominant
          harmonic in the cepstrum (lower CPP = breathier)
        """
        n_fft = 2048
        hop = int(self.config.glottal_hop_length * self.sr)

        # Compute magnitude spectrum
        stft = librosa.stft(audio, n_fft=n_fft, hop_length=hop)
        magnitude = np.abs(stft)
        freqs = librosa.fft_frequencies(sr=self.sr, n_fft=n_fft)

        # 1. Spectral tilt (dB/octave)
        mag_db = librosa.amplitude_to_db(magnitude + 1e-10)
        mean_spectrum = np.mean(mag_db, axis=1)
        spectral_tilt = self._compute_spectral_tilt(freqs, mean_spectrum)

        # 2. High-frequency energy ratio (energy above 4kHz / total energy)
        hf_boundary = 4000
        hf_mask = freqs >= hf_boundary
        total_energy = np.sum(magnitude ** 2)
        hf_energy = np.sum(magnitude[hf_mask, :] ** 2)
        hf_ratio = hf_energy / (total_energy + 1e-10)

        # 3. Cepstral Peak Prominence (CPP)
        cpp = self._compute_cpp(audio)

        return np.array([spectral_tilt, hf_ratio, cpp], dtype=np.float32)

    # ------------------------------------------------------------------
    # Vocal Tremor
    # ------------------------------------------------------------------

    def _extract_tremor(self, audio: np.ndarray) -> np.ndarray:
        """
        Detect and characterize vocal tremor.

        PD tremor typically occurs at 3-7 Hz and can affect both
        pitch (frequency tremor) and amplitude (intensity tremor).
        We analyze modulation of the F0 and amplitude contours
        in the tremor frequency band.

        Features:
        - Tremor frequency: dominant frequency of modulation (Hz)
        - Tremor intensity: power in the tremor band
        - Tremor regularity: how periodic the tremor is
        """
        hop_len = int(self.config.glottal_hop_length * self.sr)

        # Extract F0 contour
        f0, voiced_flag, voiced_probs = librosa.pyin(
            audio,
            fmin=75,
            fmax=500,
            sr=self.sr,
            hop_length=hop_len,
        )

        # Extract amplitude envelope
        rms = librosa.feature.rms(y=audio, hop_length=hop_len)[0]

        # Analyze tremor in both contours
        f0_tremor = self._analyze_tremor_in_contour(f0, hop_len)
        amp_tremor = self._analyze_tremor_in_contour(rms, hop_len)

        return np.array([
            f0_tremor[0],    # F0 tremor frequency
            f0_tremor[1],    # F0 tremor intensity
            amp_tremor[1],   # Amplitude tremor intensity
        ], dtype=np.float32)

    def _analyze_tremor_in_contour(
        self,
        contour: np.ndarray,
        hop_length: int,
    ) -> tuple:
        """
        Analyze a contour (F0 or amplitude) for tremor characteristics.

        Returns (tremor_frequency_hz, tremor_power_ratio).
        """
        # Interpolate NaN values and detrend
        valid = ~np.isnan(contour)
        if np.sum(valid) < 10:
            return (0.0, 0.0)

        # Interpolate over NaN gaps
        x = np.arange(len(contour))
        contour_interp = np.interp(x, x[valid], contour[valid])

        # Detrend (remove slow drift)
        contour_detrended = scipy_signal.detrend(contour_interp)

        # Compute rate of the contour (frames per second)
        contour_sr = self.sr / hop_length

        # Compute PSD in the tremor frequency band
        nperseg = min(256, len(contour_detrended))
        if nperseg < 16:
            return (0.0, 0.0)

        freqs, psd = scipy_signal.welch(
            contour_detrended,
            fs=contour_sr,
            nperseg=nperseg,
        )

        # Find tremor band
        lo, hi = self.config.tremor_freq_range
        tremor_mask = (freqs >= lo) & (freqs <= hi)

        if not np.any(tremor_mask):
            return (0.0, 0.0)

        # Dominant tremor frequency
        tremor_psd = psd[tremor_mask]
        tremor_freqs = freqs[tremor_mask]
        peak_idx = np.argmax(tremor_psd)
        tremor_freq = tremor_freqs[peak_idx]

        # Tremor power ratio (tremor band energy / total energy)
        total_power = np.sum(psd)
        tremor_power = np.sum(tremor_psd)
        tremor_ratio = tremor_power / (total_power + 1e-10)

        return (float(tremor_freq), float(tremor_ratio))

    # ------------------------------------------------------------------
    # Helper Methods
    # ------------------------------------------------------------------

    @staticmethod
    def _levinson_durbin(autocorr: np.ndarray, order: int):
        """Levinson-Durbin recursion for LP coefficient estimation."""
        if len(autocorr) < order + 1:
            return None
        if autocorr[0] == 0:
            return None

        coeffs = np.zeros(order + 1)
        coeffs[0] = 1.0
        error = autocorr[0]

        for i in range(1, order + 1):
            reflection = -np.sum(coeffs[1:i] * autocorr[i - 1:0:-1]) - autocorr[i]
            reflection /= (error + 1e-10)

            # Update coefficients
            new_coeffs = coeffs.copy()
            for j in range(1, i):
                new_coeffs[j] = coeffs[j] + reflection * coeffs[i - j]
            new_coeffs[i] = reflection
            coeffs = new_coeffs

            error *= (1 - reflection ** 2)
            if error <= 0:
                return None

        return coeffs

    @staticmethod
    def _estimate_open_quotient(glottal: np.ndarray) -> float:
        """Estimate glottal open quotient from inverse-filtered signal."""
        # Find zero crossings
        zero_crossings = np.where(np.diff(np.sign(glottal)))[0]
        if len(zero_crossings) < 3:
            return np.nan

        # Estimate period from zero crossing intervals
        intervals = np.diff(zero_crossings)
        if len(intervals) < 2:
            return np.nan

        # OQ ~ ratio of positive phase to full period
        # (simplified: using zero crossings as proxy)
        period = np.median(intervals) * 2
        open_phase = np.median(intervals)
        oq = open_phase / period if period > 0 else np.nan
        return float(oq)

    @staticmethod
    def _estimate_naq(glottal: np.ndarray) -> float:
        """Estimate Normalized Amplitude Quotient."""
        # Peak amplitude of glottal pulse
        ac_peak = np.max(np.abs(glottal))
        if ac_peak == 0:
            return np.nan

        # Derivative peak (maximum closing velocity)
        glottal_deriv = np.diff(glottal)
        dpeak = np.max(np.abs(glottal_deriv))

        # NAQ = ac_peak / (dpeak * period)
        # Simplified: use ratio without period normalization
        naq = ac_peak / (dpeak + 1e-10)
        return float(naq)

    @staticmethod
    def _compute_spectral_tilt(freqs: np.ndarray, spectrum_db: np.ndarray) -> float:
        """Compute spectral tilt as linear regression slope in dB/Hz."""
        # Only use voiced frequency range
        mask = (freqs >= 100) & (freqs <= 5000)
        if np.sum(mask) < 2:
            return 0.0

        x = np.log2(freqs[mask] + 1e-10)
        y = spectrum_db[mask]

        # Linear regression
        coeffs = np.polyfit(x, y, 1)
        return float(coeffs[0])  # Slope in dB/octave

    def _compute_cpp(self, audio: np.ndarray) -> float:
        """
        Compute Cepstral Peak Prominence (CPP).

        CPP measures the strength of the harmonic structure by finding
        the peak in the cepstrum within the expected pitch period range.
        Lower CPP = more noise/breathiness.
        """
        # Compute cepstrum
        n_fft = 2048
        windowed = audio[:n_fft] * np.hamming(min(n_fft, len(audio)))
        if len(windowed) < n_fft:
            windowed = np.pad(windowed, (0, n_fft - len(windowed)))

        spectrum = np.fft.rfft(windowed)
        log_spectrum = np.log(np.abs(spectrum) + 1e-10)
        cepstrum = np.fft.irfft(log_spectrum)

        # Search for peak in pitch period range (2ms to 13ms -> 75-500 Hz)
        min_quefrency = int(self.sr / 500)  # ~500 Hz
        max_quefrency = int(self.sr / 75)   # ~75 Hz

        if max_quefrency >= len(cepstrum):
            max_quefrency = len(cepstrum) - 1

        if min_quefrency >= max_quefrency:
            return 0.0

        search_region = np.abs(cepstrum[min_quefrency:max_quefrency])
        peak = np.max(search_region)

        # CPP = peak value minus the regression line at that point
        # Simplified: use peak value relative to mean
        baseline = np.mean(search_region)
        cpp = peak - baseline

        return float(cpp)
