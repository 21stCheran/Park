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

- **Respiratory-speech coupling**: Abnormal breathing patterns during
  speech, including louder respiration, irregular breath groups, and
  altered pause-to-respiration relationships (reflecting impaired
  respiratory motor control)

- **Unvoiced consonant dynamics**: Changes in stop consonant duration
  and fricative energy decay, reflecting articulatory precision deficits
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

        # 4. Respiratory-speech coupling
        features["respiratory"] = self._extract_respiratory_features(audio)

        # 5. Unvoiced consonant dynamics
        features["unvoiced"] = self._extract_unvoiced_features(audio)

        # Concatenate all
        features["all"] = np.concatenate([
            features["pause"],
            features["syllable"],
            features["rhythm"],
            features["respiratory"],
            features["unvoiced"],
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
    # Respiratory-Speech Coupling
    # ------------------------------------------------------------------

    def _extract_respiratory_features(self, audio: np.ndarray) -> np.ndarray:
        """
        Measure respiratory patterns during speech.

        Respiration is estimated from the low-frequency amplitude envelope
        (~0.2-2 Hz breathing rate). We measure how loudly the speaker
        breathes relative to speech, the regularity of breath groups,
        and the coupling between pauses and respiratory cycles.

        PD-relevant: patients often have louder, more irregular breathing,
        shorter breath groups, and impaired coordination between breathing
        and speech timing.
        """
        frame_length = int(0.025 * self.sr)
        hop_length = int(0.010 * self.sr)
        frame_dur = hop_length / self.sr
        total_duration = len(audio) / self.sr

        energy = librosa.feature.rms(
            y=audio, frame_length=frame_length, hop_length=hop_length
        )[0]
        energy_db = librosa.amplitude_to_db(energy + 1e-10, ref=np.max)

        # Identify silent/pause frames (potential respiration regions)
        is_silent = energy_db < self.config.silence_threshold_db
        min_pause_frames = int(self.config.min_pause_duration / frame_dur)
        pause_regions = self._find_regions(is_silent, min_length=min_pause_frames)

        # Identify speech (voiced) frames
        speech_threshold = np.mean(energy_db) - np.std(energy_db)
        is_speech = energy_db > speech_threshold
        speech_regions = self._find_regions(is_speech, min_length=3)

        if len(pause_regions) < 2 or len(speech_regions) < 2:
            return np.zeros(4, dtype=np.float32)

        pause_durations = np.array([r[1] - r[0] for r in pause_regions]) * frame_dur
        speech_durations = np.array([r[1] - r[0] for r in speech_regions]) * frame_dur

        # 1. Relative loudness of respiration (dB)
        # Mean energy during pauses vs mean energy during speech
        pause_energies = []
        for start, end in pause_regions:
            pause_energies.append(np.mean(energy_db[start:end]))
        speech_energies = []
        for start, end in speech_regions:
            speech_energies.append(np.mean(energy_db[start:end]))
        respiration_loudness = np.mean(pause_energies) - np.mean(speech_energies)

        # 2. Pause intervals per breath group
        # Estimate breathing rate from low-frequency envelope modulation
        nyquist = (1.0 / frame_dur) / 2
        breath_cutoff = min(2.0 / nyquist, 0.99)
        if breath_cutoff > 0:
            b, a = scipy_signal.butter(2, breath_cutoff, btype='low')
            breath_envelope = scipy_signal.filtfilt(b, a, energy)
            # Count breath cycles (peaks in the breathing envelope)
            min_breath_dist = int(1.0 / frame_dur)  # minimum 1s between breaths
            breath_peaks, _ = scipy_signal.find_peaks(
                breath_envelope, distance=max(min_breath_dist, 1)
            )
            n_breaths = max(len(breath_peaks), 1)
        else:
            n_breaths = 1
        pauses_per_breath = len(pause_regions) / n_breaths

        # 3. Speech respiration rate (breath groups per minute)
        respiration_rate = (n_breaths / total_duration) * 60.0

        # 4. Latency of respiratory exchange
        # Mean time between end of speech region and start of next speech region
        # (captures how quickly speaker resumes after a breath)
        exchange_latencies = []
        for i in range(len(speech_regions) - 1):
            gap = (speech_regions[i + 1][0] - speech_regions[i][1]) * frame_dur
            if gap > 0:
                exchange_latencies.append(gap)
        mean_latency = np.mean(exchange_latencies) if exchange_latencies else 0.0

        return np.array([
            respiration_loudness,    # Relative loudness of respiration (dB)
            pauses_per_breath,       # Pause intervals per respiration cycle
            respiration_rate,        # Speech respiration rate (/min)
            mean_latency,            # Latency of respiratory exchange (s)
        ], dtype=np.float32)

    # ------------------------------------------------------------------
    # Unvoiced Consonant Dynamics
    # ------------------------------------------------------------------

    def _extract_unvoiced_features(self, audio: np.ndarray) -> np.ndarray:
        """
        Analyze unvoiced consonant segments (stops and fricatives).

        Unvoiced stops (p, t, k) and fricatives (s, f, sh) require precise
        articulatory control. PD patients show altered stop durations and
        fricative energy decay due to imprecise tongue/lip movements.

        PD-relevant: longer/more variable unvoiced stop durations, faster
        fricative energy decay, and wider gaps between voiced intervals.
        """
        frame_length = int(0.025 * self.sr)
        hop_length = int(0.010 * self.sr)
        frame_dur = hop_length / self.sr

        energy = librosa.feature.rms(
            y=audio, frame_length=frame_length, hop_length=hop_length
        )[0]
        energy_db = librosa.amplitude_to_db(energy + 1e-10, ref=np.max)

        # Voiced/unvoiced classification
        threshold = np.mean(energy_db) - np.std(energy_db)
        is_voiced = energy_db > threshold

        voiced_regions = self._find_regions(is_voiced, min_length=3)
        unvoiced_regions = self._find_regions(~is_voiced, min_length=2)

        if len(unvoiced_regions) < 2 or len(voiced_regions) < 2:
            return np.zeros(4, dtype=np.float32)

        unvoiced_durations = np.array([r[1] - r[0] for r in unvoiced_regions]) * frame_dur
        voiced_durations = np.array([r[1] - r[0] for r in voiced_regions]) * frame_dur

        # 1. Mean duration of unvoiced stops (short unvoiced segments < 100ms)
        stop_mask = unvoiced_durations < 0.1
        stop_durations = unvoiced_durations[stop_mask]
        mean_stop_duration = np.mean(stop_durations) * 1000 if len(stop_durations) > 0 else 0.0  # ms

        # 2. Decay of unvoiced fricatives
        # For longer unvoiced segments (>100ms, likely fricatives),
        # measure how quickly energy decays within the segment
        decay_rates = []
        for start, end in unvoiced_regions:
            dur = (end - start) * frame_dur
            if dur >= 0.1 and end - start >= 4:  # fricative-length segments
                seg_energy = energy_db[start:end]
                # Linear fit to energy contour within segment
                x = np.arange(len(seg_energy)) * frame_dur
                if len(x) >= 2:
                    slope = np.polyfit(x, seg_energy, 1)[0]
                    decay_rates.append(slope)  # dB/s (negative = decaying)
        mean_decay = np.mean(decay_rates) if decay_rates else 0.0

        # 3. Gaping between voiced intervals (rate of gaps per minute)
        total_duration = len(audio) / self.sr
        gaping_rate = (len(unvoiced_regions) / total_duration) * 60.0

        # 4. Speech timing acceleration
        # Rate of change in inter-syllable intervals (festination detection)
        # Use voiced region onsets as proxy for syllable timing
        if len(voiced_regions) >= 3:
            onset_times = np.array([r[0] for r in voiced_regions]) * frame_dur
            intervals = np.diff(onset_times)
            if len(intervals) >= 2:
                # Acceleration = slope of interval durations over time
                x = np.arange(len(intervals))
                acceleration = np.polyfit(x, intervals, 1)[0]  # s per interval
            else:
                acceleration = 0.0
        else:
            acceleration = 0.0

        return np.array([
            mean_stop_duration,    # Duration of unvoiced stops (ms)
            mean_decay,            # Decay of unvoiced fricatives (dB/s)
            gaping_rate,           # Gaping between voiced intervals (/min)
            acceleration,          # Speech timing acceleration (s/interval)
        ], dtype=np.float32)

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
