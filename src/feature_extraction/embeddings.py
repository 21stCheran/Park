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
    ):
        self.config = config
        self.device = device

        # Try to load from cache first, then fall back to downloading
        # This helps with SSL certificate issues
        try:
            # First try with local files only (no network)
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
            # If local load fails, try downloading (with SSL workaround if needed)
            print(f"  Downloading {config.model_name} from Hugging Face...")
            # Set environment variable to help with SSL issues
            os.environ["HF_HUB_DISABLE_SSL_VERIFY"] = "1"
            os.environ["CURL_CA_BUNDLE"] = ""
            
            self.processor = Wav2Vec2Processor.from_pretrained(config.model_name)
            if "hubert" in config.model_name.lower():
                self.model = HubertModel.from_pretrained(config.model_name)
            else:
                self.model = Wav2Vec2Model.from_pretrained(config.model_name)

        self.model = self.model.to(device)
        self.model.eval()

        # Learnable attention pooling weights (if using attention pooling)
        if config.pooling == "attention":
            self.attention_weights = torch.nn.Linear(
                config.embedding_dim, 1
            ).to(device)

    @torch.no_grad()
    def extract(self, audio: np.ndarray, sr: int = 16000) -> Dict[str, np.ndarray]:
        """
        Extract embeddings from audio waveform.

        Args:
            audio: Raw waveform, shape (num_samples,)
            sr: Sample rate (model expects 16kHz)

        Returns:
            Dict with:
                - "embedding": pooled embedding vector, shape (embedding_dim,)
                - "frame_embeddings": per-frame embeddings, shape (n_frames, embedding_dim)
        """
        # Truncate if too long (to avoid OOM)
        max_samples = int(self.config.max_length_sec * sr)
        if len(audio) > max_samples:
            audio = audio[:max_samples]

        # Process input through the model's feature extractor
        inputs = self.processor(
            audio,
            sampling_rate=sr,
            return_tensors="pt",
            padding=True,
        )
        input_values = inputs.input_values.to(self.device)

        # Forward pass — get hidden states from all layers
        outputs = self.model(
            input_values,
            output_hidden_states=True,
        )

        # Select the target layer's hidden states
        hidden_states = outputs.hidden_states  # tuple of (batch, frames, dim)
        layer_output = hidden_states[self.config.layer]  # (1, n_frames, 768)
        frame_embeddings = layer_output.squeeze(0)  # (n_frames, 768)

        # Pool across time dimension
        if self.config.pooling == "mean":
            pooled = frame_embeddings.mean(dim=0)
        elif self.config.pooling == "max":
            pooled = frame_embeddings.max(dim=0).values
        elif self.config.pooling == "attention":
            pooled = self._attention_pool(frame_embeddings)
        else:
            pooled = frame_embeddings.mean(dim=0)

        return {
            "embedding": pooled.cpu().numpy().astype(np.float32),
            "frame_embeddings": frame_embeddings.cpu().numpy().astype(np.float32),
        }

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

    def extract_batch(
        self,
        audio_batch: np.ndarray,
        sr: int = 16000,
    ) -> np.ndarray:
        """
        Extract embeddings for a batch of audio waveforms.

        Args:
            audio_batch: shape (batch_size, num_samples)
            sr: Sample rate

        Returns:
            Pooled embeddings, shape (batch_size, embedding_dim)
        """
        embeddings = []
        for audio in audio_batch:
            result = self.extract(audio, sr)
            embeddings.append(result["embedding"])
        return np.stack(embeddings)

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
