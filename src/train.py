"""
Training Script
================
Handles the complete training pipeline:
1. Feature extraction from all four branches
2. Model training with multi-task loss
3. Validation monitoring with early stopping
4. Model checkpointing
5. Training visualization
"""

import os
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import PipelineConfig, get_config
from .feature_extraction import (
    ClassicalFeatureExtractor,
    SpeechEmbeddingExtractor,
    ArticulatoryFeatureExtractor,
    GlottalFeatureExtractor,
)
from .model.multitask import MultiTaskPDModel, MultiTaskLoss


class FeatureCache:
    """
    Cache extracted features to avoid recomputing them every epoch.

    Feature extraction (especially wav2vec2) is expensive. We extract
    once and cache to disk, then load from cache during training.
    """

    def __init__(self, cache_dir: Path):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def get_cache_path(self, audio_id: str) -> Path:
        return self.cache_dir / f"{audio_id}.npz"

    def has(self, audio_id: str) -> bool:
        return self.get_cache_path(audio_id).exists()

    def save(self, audio_id: str, features: Dict[str, np.ndarray]):
        np.savez(self.get_cache_path(audio_id), **features)

    def load(self, audio_id: str) -> Dict[str, np.ndarray]:
        data = np.load(self.get_cache_path(audio_id))
        return dict(data)


def extract_all_features(
    audio: np.ndarray,
    config: PipelineConfig,
    classical_extractor: ClassicalFeatureExtractor,
    embedding_extractor: SpeechEmbeddingExtractor,
    articulatory_extractor: ArticulatoryFeatureExtractor,
    glottal_extractor: GlottalFeatureExtractor,
) -> Dict[str, np.ndarray]:
    """
    Run all four feature extraction branches on a single audio sample.

    Returns a dict with feature vectors from each branch.
    """
    # Branch 1: Classical acoustic features
    classical = classical_extractor.extract(audio)

    # Branch 2: Self-supervised embeddings
    embedding = embedding_extractor.extract(audio, sr=config.audio.sample_rate)

    # Branch 3: Articulatory timing features
    articulatory = articulatory_extractor.extract(audio)

    # Branch 4: Glottal/breath features
    glottal = glottal_extractor.extract(audio)

    return {
        "classical": classical["all"],
        "embedding": embedding["embedding"],
        "articulatory": articulatory["all"],
        "glottal": glottal["all"],
    }


def extract_features_for_dataset(
    dataloader: DataLoader,
    config: PipelineConfig,
    cache: FeatureCache,
    device: str = "cpu",
) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """
    Extract and cache features for an entire dataset split.

    Returns:
        features_dict: maps branch name to (N, dim) array
        labels: (N,) array of binary labels
        severities: (N,) array of severity scores
    """
    # Initialize extractors
    classical_ext = ClassicalFeatureExtractor(config.classical, config.audio.sample_rate)
    embedding_ext = SpeechEmbeddingExtractor(config.embedding, device=device)
    articulatory_ext = ArticulatoryFeatureExtractor(config.articulatory, config.audio.sample_rate)
    glottal_ext = GlottalFeatureExtractor(config.glottal, config.audio.sample_rate)

    all_classical, all_embedding, all_articulatory, all_glottal = [], [], [], []
    all_labels, all_severities = [], []

    for batch in tqdm(dataloader, desc="Extracting features"):
        for i in range(len(batch["audio"])):
            audio = batch["audio"][i].numpy()
            subject_id = batch["subject_id"][i]
            task = batch["speech_task"][i]
            cache_key = f"{subject_id}_{task}_{i}"

            if cache.has(cache_key):
                feats = cache.load(cache_key)
            else:
                feats = extract_all_features(
                    audio, config,
                    classical_ext, embedding_ext,
                    articulatory_ext, glottal_ext,
                )
                cache.save(cache_key, feats)

            all_classical.append(feats["classical"])
            all_embedding.append(feats["embedding"])
            all_articulatory.append(feats["articulatory"])
            all_glottal.append(feats["glottal"])
            all_labels.append(batch["label"][i].item())
            all_severities.append(batch["severity"][i].item())

    features = {
        "classical": np.stack(all_classical),
        "embedding": np.stack(all_embedding),
        "articulatory": np.stack(all_articulatory),
        "glottal": np.stack(all_glottal),
    }

    return features, np.array(all_labels), np.array(all_severities)


class Trainer:
    """Manages the training loop with validation and early stopping."""

    def __init__(
        self,
        model: MultiTaskPDModel,
        config: PipelineConfig,
        device: str = "cpu",
        train_labels: np.ndarray = None,
    ):
        self.model = model.to(device)
        self.config = config
        self.device = device

        # Compute class weights to handle imbalanced data
        # CRITICAL: Weight minority class MORE heavily (inverse frequency)
        class_weights = None
        if train_labels is not None:
            n_hc = max((train_labels == 0).sum(), 1)
            n_pd = max((train_labels == 1).sum(), 1)
            n_total = n_hc + n_pd
            # Inverse frequency: more samples = lower weight
            # This gives minority class higher weight
            class_weights = torch.tensor(
                [n_total / (2.0 * n_hc), n_total / (2.0 * n_pd)],
                dtype=torch.float32,
            )
            class_weights = class_weights.to(device)
            print(f"Class weights: HC={class_weights[0]:.3f}, PD={class_weights[1]:.3f}")

        # Get config values with defaults for backward compatibility
        diversity_weight = getattr(config.model, 'diversity_weight', 0.1)
        label_smoothing = getattr(config.model, 'label_smoothing', 0.1)
        focal_gamma = getattr(config.model, 'focal_gamma', 2.0)

        self.criterion = MultiTaskLoss(
            classification_weight=config.model.classification_weight,
            severity_weight=config.model.severity_weight,
            diversity_weight=diversity_weight,
            class_weights=class_weights,
            label_smoothing=label_smoothing,
            focal_gamma=focal_gamma,
        )

        self.optimizer = AdamW(
            model.parameters(),
            lr=config.model.learning_rate,
            weight_decay=config.model.weight_decay,
        )

        # Get warmup epochs with default
        warmup_epochs = getattr(config.model, 'warmup_epochs', 10)
        self.warmup_epochs = warmup_epochs
        self.warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            self.optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs
        )
        self.main_scheduler = CosineAnnealingWarmRestarts(
            self.optimizer, T_0=20, T_mult=2
        )

        self.history = {
            "train_loss": [], "val_loss": [],
            "train_acc": [], "val_acc": [],
            "train_cls_loss": [], "val_cls_loss": [],
            "train_sev_loss": [], "val_sev_loss": [],
        }

        self.best_val_loss = float("inf")
        self.best_val_acc = 0.0
        self.patience_counter = 0
        self.output_dir = Path(config.data.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def train(
        self,
        train_features: Dict[str, np.ndarray],
        train_labels: np.ndarray,
        train_severities: np.ndarray,
        val_features: Dict[str, np.ndarray],
        val_labels: np.ndarray,
        val_severities: np.ndarray,
    ) -> dict:
        """
        Run the full training loop.

        Returns the training history.
        """
        # Convert to tensors
        train_tensors = self._to_tensors(train_features, train_labels, train_severities)
        val_tensors = self._to_tensors(val_features, val_labels, val_severities)

        print(f"\nTraining on {len(train_labels)} samples, "
              f"validating on {len(val_labels)} samples")
        print(f"PD ratio - Train: {train_labels.mean():.2%}, "
              f"Val: {val_labels.mean():.2%}\n")

        for epoch in range(self.config.model.num_epochs):
            # Train
            train_metrics = self._train_epoch(train_tensors)

            # Validate
            val_metrics = self._validate(val_tensors)

            # Update scheduler (warmup then cosine)
            if epoch < self.warmup_epochs:
                self.warmup_scheduler.step()
            else:
                self.main_scheduler.step()

            # Record history
            self.history["train_loss"].append(train_metrics["total_loss"])
            self.history["val_loss"].append(val_metrics["total_loss"])
            self.history["train_acc"].append(train_metrics["accuracy"])
            self.history["val_acc"].append(val_metrics["accuracy"])
            self.history["train_cls_loss"].append(train_metrics["cls_loss"])
            self.history["val_cls_loss"].append(val_metrics["cls_loss"])
            self.history["train_sev_loss"].append(train_metrics["sev_loss"])
            self.history["val_sev_loss"].append(val_metrics["sev_loss"])

            # Print progress
            if (epoch + 1) % 5 == 0 or epoch == 0:
                lr = self.optimizer.param_groups[0]['lr']
                print(
                    f"Epoch {epoch+1:3d}/{self.config.model.num_epochs} | "
                    f"LR: {lr:.2e} | "
                    f"Loss: {train_metrics['total_loss']:.3f}/{val_metrics['total_loss']:.3f} | "
                    f"Acc: {train_metrics['accuracy']:.2f}/{val_metrics['accuracy']:.2f} | "
                    f"HC: {val_metrics.get('hc_acc', 0):.2f} PD: {val_metrics.get('pd_acc', 0):.2f}"
                )

            # Early stopping check - use balanced accuracy to prevent class collapse
            # Balanced accuracy = average of per-class accuracies
            val_balanced_acc = (val_metrics.get('hc_acc', 0) + val_metrics.get('pd_acc', 0)) / 2
            
            improved = False
            # ONLY consider improvement if BOTH classes have reasonable accuracy
            min_class_acc = min(val_metrics.get('hc_acc', 0), val_metrics.get('pd_acc', 0))
            
            # Only save model if:
            # 1. Both classes have >30% accuracy (not collapsed)
            # 2. Either loss improved OR balanced accuracy improved
            if min_class_acc > 0.3:
                if val_metrics["total_loss"] < self.best_val_loss - 0.005:
                    self.best_val_loss = val_metrics["total_loss"]
                    improved = True
                if val_balanced_acc > self.best_val_acc + 0.02:
                    self.best_val_acc = val_balanced_acc
                    improved = True
            
            if improved:
                self.patience_counter = 0
                self._save_checkpoint("best_model.pt")
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.config.model.patience:
                    print(f"\nEarly stopping at epoch {epoch+1}")
                    break

        # Save final model and history
        self._save_checkpoint("final_model.pt")
        self._save_history()

        return self.history

    def _train_epoch(self, tensors: dict) -> dict:
        """Run one training epoch with class-balanced sampling."""
        self.model.train()

        n = len(tensors["labels"])
        bs = self.config.model.batch_size
        labels_np = tensors["labels"].numpy()
        
        # Balanced sampling: sample equal numbers from each class per batch
        hc_indices = np.where(labels_np == 0)[0]
        pd_indices = np.where(labels_np == 1)[0]
        
        # Shuffle both
        np.random.shuffle(hc_indices)
        np.random.shuffle(pd_indices)
        
        # Create balanced batches
        total_loss = 0
        total_cls_loss = 0
        total_sev_loss = 0
        correct = 0
        count = 0
        correct_hc = 0
        correct_pd = 0
        count_hc = 0
        count_pd = 0

        # Number of iterations = enough to see most samples
        n_iters = max(len(hc_indices), len(pd_indices)) * 2 // (bs // 2) + 1
        
        for i in range(n_iters):
            # Sample half batch from each class (with replacement if needed)
            half_bs = bs // 2
            hc_batch = np.random.choice(hc_indices, size=half_bs, replace=True)
            pd_batch = np.random.choice(pd_indices, size=half_bs, replace=True)
            idx = torch.tensor(np.concatenate([hc_batch, pd_batch]))
            
            # Shuffle the batch
            perm = torch.randperm(len(idx))
            idx = idx[perm]

            classical = tensors["classical"][idx].to(self.device)
            embedding = tensors["embedding"][idx].to(self.device)
            articulatory = tensors["articulatory"][idx].to(self.device)
            glottal = tensors["glottal"][idx].to(self.device)
            labels = tensors["labels"][idx].to(self.device)
            severities = tensors["severities"][idx].to(self.device)

            # Forward pass
            outputs = self.model(classical, embedding, articulatory, glottal)
            losses = self.criterion(outputs, labels, severities)

            # Backward pass
            self.optimizer.zero_grad()
            losses["total_loss"].backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            # Track metrics
            batch_size = len(idx)
            total_loss += losses["total_loss"].item() * batch_size
            total_cls_loss += losses["classification_loss"].item() * batch_size
            total_sev_loss += losses["severity_loss"].item() * batch_size
            preds = outputs["logits"].argmax(dim=-1)
            correct += (preds == labels).sum().item()
            count += batch_size
            
            # Per-class accuracy tracking
            hc_mask = labels == 0
            pd_mask = labels == 1
            correct_hc += (preds[hc_mask] == labels[hc_mask]).sum().item()
            correct_pd += (preds[pd_mask] == labels[pd_mask]).sum().item()
            count_hc += hc_mask.sum().item()
            count_pd += pd_mask.sum().item()

        return {
            "total_loss": total_loss / count,
            "cls_loss": total_cls_loss / count,
            "sev_loss": total_sev_loss / count,
            "accuracy": correct / count,
            "hc_acc": correct_hc / max(count_hc, 1),
            "pd_acc": correct_pd / max(count_pd, 1),
        }

    @torch.no_grad()
    def _validate(self, tensors: dict) -> dict:
        """Run validation with per-class accuracy tracking."""
        self.model.eval()

        classical = tensors["classical"].to(self.device)
        embedding = tensors["embedding"].to(self.device)
        articulatory = tensors["articulatory"].to(self.device)
        glottal = tensors["glottal"].to(self.device)
        labels = tensors["labels"].to(self.device)
        severities = tensors["severities"].to(self.device)

        outputs = self.model(classical, embedding, articulatory, glottal)
        losses = self.criterion(outputs, labels, severities)

        preds = outputs["logits"].argmax(dim=-1)
        accuracy = (preds == labels).float().mean().item()
        
        # Per-class accuracy
        hc_mask = labels == 0
        pd_mask = labels == 1
        hc_acc = (preds[hc_mask] == labels[hc_mask]).float().mean().item() if hc_mask.any() else 0.0
        pd_acc = (preds[pd_mask] == labels[pd_mask]).float().mean().item() if pd_mask.any() else 0.0

        return {
            "total_loss": losses["total_loss"].item(),
            "cls_loss": losses["classification_loss"].item(),
            "sev_loss": losses["severity_loss"].item(),
            "accuracy": accuracy,
            "hc_acc": hc_acc,
            "pd_acc": pd_acc,
        }

    def _to_tensors(
        self,
        features: Dict[str, np.ndarray],
        labels: np.ndarray,
        severities: np.ndarray,
    ) -> dict:
        """Convert numpy arrays to tensors."""
        return {
            "classical": torch.tensor(features["classical"], dtype=torch.float32),
            "embedding": torch.tensor(features["embedding"], dtype=torch.float32),
            "articulatory": torch.tensor(features["articulatory"], dtype=torch.float32),
            "glottal": torch.tensor(features["glottal"], dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.long),
            "severities": torch.tensor(severities, dtype=torch.float32),
        }

    def _save_checkpoint(self, filename: str):
        """Save model checkpoint."""
        path = self.output_dir / filename
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_val_loss": self.best_val_loss,
        }, path)

    def _save_history(self):
        """Save training history to JSON."""
        path = self.output_dir / "training_history.json"
        with open(path, "w") as f:
            json.dump(self.history, f, indent=2)
