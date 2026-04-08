"""
Self-Supervised Speech Embeddings
=================================
Extracts deep learned representations from pre-trained speech models.

**Why use pre-trained models?**
Models like wav2vec2.0 and HuBERT were trained on thousands of hours of
unlabeled speech. They learn rich representations of speech that capture
phonetic, prosodic, and speaker characteristics — potentially including
subtle patterns of motor speech disorder that hand-crafted features miss.

**wav2vec2.0** (Baevski et al., 2020):
- Trained with contrastive learning on raw audio
- Learns to predict masked speech segments
- Captures both local (phonetic) and global (prosodic) patterns

**HuBERT** (Hsu et al., 2021):
- Uses offline clustering for pseudo-labels
- Learns similar representations but with different training objective
- Often achieves complementary performance

We extract embeddings from a specified transformer layer, then pool
across time to get a fixed-size representation per utterance.
"""

import os
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F
from transformers import (
    Wav2Vec2Model,
    Wav2Vec2Processor,
    HubertModel,
    AutoProcessor,
)

from ..config import EmbeddingConfig


class SpeechEmbeddingExtractor:
    """Extract embeddings from pre-trained self-supervised speech models."""

    def __init__(
        self,
        config: EmbeddingConfig,
        device: str = "cpu",
        lazy: bool = False,
    ):
        self.config = config
        self.device = device
        self._use_amp = (device == "cuda" and torch.cuda.is_available())
        self._loaded = False
        self.model = None
        self.processor = None

        if not lazy:
            self._load_model()

    def _load_model(self):
        """Load the wav2vec2/hubert model (expensive, ~20-30s)."""
        if self._loaded:
            return
        config = self.config
        device = self.device

        try:
            self.processor = Wav2Vec2Processor.from_pretrained(
                config.model_name, local_files_only=True
            )
            if "hubert" in config.model_name.lower():
                self.model = HubertModel.from_pretrained(
                    config.model_name, local_files_only=True
                )
            else:
                self.model = Wav2Vec2Model.from_pretrained(
                    config.model_name, local_files_only=True
                )
            print(f"  Loaded {config.model_name} from local cache")
        except Exception:
            print(f"  Downloading {config.model_name} from Hugging Face...")
            os.environ["HF_HUB_DISABLE_SSL_VERIFY"] = "1"
            os.environ["CURL_CA_BUNDLE"] = ""

            self.processor = Wav2Vec2Processor.from_pretrained(config.model_name)
            if "hubert" in config.model_name.lower():
                self.model = HubertModel.from_pretrained(config.model_name)
            else:
                self.model = Wav2Vec2Model.from_pretrained(config.model_name)

        self.model = self.model.to(device)
        self.model.eval()

        if self._use_amp:
            torch.backends.cudnn.benchmark = True

        if config.pooling == "attention":
            self.attention_weights = torch.nn.Linear(
                config.embedding_dim, 1
            ).to(device)

        self._loaded = True

    @torch.no_grad()
    def extract(self, audio: np.ndarray, sr: int = 16000) -> Dict[str, np.ndarray]:
        """
        Extract embeddings from a single audio waveform.

        Args:
            audio: Raw waveform, shape (num_samples,)
            sr: Sample rate (model expects 16kHz)

        Returns:
            Dict with:
                - "embedding": pooled embedding vector, shape (embedding_dim,)
                - "frame_embeddings": per-frame embeddings, shape (n_frames, embedding_dim)
        """
        self._load_model()
        # Truncate if too long (to avoid OOM)
        max_samples = int(self.config.max_length_sec * sr)
        if len(audio) > max_samples:
            audio = audio[:max_samples]

        # Process input
        inputs = self.processor(
            audio,
            sampling_rate=sr,
            return_tensors="pt",
            padding=False,
        )
        input_values = inputs.input_values.to(self.device)

        # Forward pass with AMP and only request the layer we need
        # Using output_hidden_states only when we need a non-last layer
        need_hidden = (self.config.layer != -1)

        if self._use_amp:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                outputs = self.model(
                    input_values,
                    output_hidden_states=need_hidden,
                )
        else:
            outputs = self.model(
                input_values,
                output_hidden_states=need_hidden,
            )

        if need_hidden:
            frame_embeddings = outputs.hidden_states[self.config.layer].squeeze(0)
        else:
            # last_hidden_state is always returned — no need for the full tuple
            frame_embeddings = outputs.last_hidden_state.squeeze(0)

        # Pool across time dimension (in FP32 for numerical stability)
        frame_embeddings = frame_embeddings.float()
        pooled = self._pool(frame_embeddings)

        return {
            "embedding": pooled.cpu().numpy().astype(np.float32),
            "frame_embeddings": frame_embeddings.cpu().numpy().astype(np.float32),
        }

    def _pool(self, frame_embeddings: torch.Tensor) -> torch.Tensor:
        """Pool frame-level embeddings to a single vector."""
        if self.config.pooling == "mean":
            return frame_embeddings.mean(dim=0)
        elif self.config.pooling == "max":
            return frame_embeddings.max(dim=0).values
        elif self.config.pooling == "attention":
            return self._attention_pool(frame_embeddings)
        return frame_embeddings.mean(dim=0)

    def _pool_batch(self, hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Pool a batch of frame embeddings, respecting padding via attention_mask.
        hidden: (B, T, D), attention_mask: (B, T)."""
        mask = attention_mask.unsqueeze(-1).float()  # (B, T, 1)
        if self.config.pooling == "mean":
            return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        elif self.config.pooling == "max":
            hidden = hidden.masked_fill(mask == 0, -1e9)
            return hidden.max(dim=1).values
        # Fallback to mean
        return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)

    def _attention_pool(self, frame_embeddings: torch.Tensor) -> torch.Tensor:
        """
        Attention-weighted pooling: learn which frames are most important.

        Instead of treating all time frames equally (mean pooling),
        this lets the model learn to focus on the most informative
        parts of the utterance for PD detection.
        """
        # Compute attention scores
        scores = self.attention_weights(frame_embeddings)  # (n_frames, 1)
        weights = F.softmax(scores, dim=0)  # (n_frames, 1)

        # Weighted sum
        pooled = (frame_embeddings * weights).sum(dim=0)  # (embedding_dim,)
        return pooled

    @torch.no_grad()
    def extract_batch(
        self,
        audio_list: list,
        sr: int = 16000,
    ) -> np.ndarray:
        """
        Extract embeddings for a batch of audio waveforms on GPU in parallel.

        Args:
            audio_list: list of 1-D numpy arrays (can be different lengths)
            sr: Sample rate

        Returns:
            Pooled embeddings, shape (batch_size, embedding_dim)
        """
        self._load_model()
        max_samples = int(self.config.max_length_sec * sr)
        # Truncate long clips
        clipped = [a[:max_samples] if len(a) > max_samples else a for a in audio_list]

        # Processor pads to the longest clip in the batch and returns attention_mask
        inputs = self.processor(
            clipped,
            sampling_rate=sr,
            return_tensors="pt",
            padding=True,
        )
        input_values = inputs.input_values.to(self.device)
        attention_mask = inputs.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)

        need_hidden = (self.config.layer != -1)

        if self._use_amp:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                outputs = self.model(
                    input_values,
                    attention_mask=attention_mask,
                    output_hidden_states=need_hidden,
                )
        else:
            outputs = self.model(
                input_values,
                attention_mask=attention_mask,
                output_hidden_states=need_hidden,
            )

        if need_hidden:
            hidden = outputs.hidden_states[self.config.layer]
        else:
            hidden = outputs.last_hidden_state

        hidden = hidden.float()

        # Build a frame-level mask from the model's output length
        # wav2vec2 downsamples input by ~320x, so attention_mask needs adjusting
        B, T, D = hidden.shape
        if attention_mask is not None and attention_mask.shape[1] != T:
            # Downsample the attention mask to match hidden state length
            ratio = attention_mask.shape[1] / T
            frame_mask = attention_mask[:, ::max(1, int(ratio))][:, :T]
            # Ensure correct length
            if frame_mask.shape[1] < T:
                frame_mask = F.pad(frame_mask, (0, T - frame_mask.shape[1]), value=0)
            elif frame_mask.shape[1] > T:
                frame_mask = frame_mask[:, :T]
        elif attention_mask is not None:
            frame_mask = attention_mask
        else:
            frame_mask = torch.ones(B, T, device=self.device)

        pooled = self._pool_batch(hidden, frame_mask)  # (B, D)
        return pooled.cpu().numpy().astype(np.float32)

    def get_layer_embeddings(
        self,
        audio: np.ndarray,
        sr: int = 16000,
        layers: Optional[list] = None,
    ) -> Dict[int, np.ndarray]:
        """
        Extract embeddings from multiple transformer layers.

        Different layers capture different levels of abstraction:
        - Early layers: acoustic/phonetic features
        - Middle layers: linguistic features
        - Late layers: task-specific features

        This can be useful for understanding which level of representation
        is most discriminative for PD detection.
        """
        max_samples = int(self.config.max_length_sec * sr)
        if len(audio) > max_samples:
            audio = audio[:max_samples]

        inputs = self.processor(
            audio, sampling_rate=sr, return_tensors="pt", padding=True
        )
        input_values = inputs.input_values.to(self.device)

        with torch.no_grad():
            outputs = self.model(input_values, output_hidden_states=True)

        hidden_states = outputs.hidden_states
        if layers is None:
            layers = list(range(len(hidden_states)))

        result = {}
        for layer_idx in layers:
            if 0 <= layer_idx < len(hidden_states):
                h = hidden_states[layer_idx].squeeze(0)
                result[layer_idx] = h.mean(dim=0).cpu().numpy().astype(np.float32)

        return result
