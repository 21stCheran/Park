# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Parkinson's Disease detection from speech recordings using sklearn classifiers. Extracts four feature branches from audio, concatenates them, and classifies PD vs healthy controls. Primary metric: Leave-One-Subject-Out (LOSO) cross-validation accuracy. Best result: **90.16% accuracy on Italian PVS dataset** (55/61 subjects) using per-fold classifier selection.

## Environment

- Conda environment: `conda activate PD`
- Install: `pip install -r requirements.txt`
- Python with PyTorch + CUDA (falls back to CPU)

## Running

```bash
python run_pipeline.py              # All experiments (1-4)
python run_pipeline.py --exp 1      # Train classifier + generate plots (MDVR)
python run_pipeline.py --exp 2      # LOSO cross-validation (MDVR, primary metric)
python run_pipeline.py --exp 3      # UCI dataset independent validation
python run_pipeline.py --exp 4      # Multi-modal comparison (MDVR + Figshare)
python run_pipeline.py --exp 5      # Cross-dataset comparison (MDVR vs Italian PVS)
python run_pipeline.py --exp 6      # Augmented subjects + ensemble classifier
python run_pipeline.py --exp 7      # Tuned LOSO on Italian PVS (best results, full outputs)
python run_pipeline.py --exp 1 2    # Multiple experiments
```

First run takes ~1 hour (wav2vec2 extraction). Subsequent runs ~14 seconds (features cached in `cache/`).
Experiment 7 takes ~20 minutes (per-fold inner CV on 61 subjects).

## Architecture

The pipeline is a single-script orchestration (`run_pipeline.py`) calling into `src/` modules:

**Feature extraction** (`src/feature_extraction/`): Four parallel branches, each producing a fixed-dim vector per audio chunk:
- `classical.py` (109 dims) — MFCC, jitter, shimmer, HNR, formants via librosa + parselmouth
- `embeddings.py` (768 dims -> PCA 50) — wav2vec2 mean-pooled embeddings via transformers
- `articulatory.py` (20 dims) — pause rate, syllable rate, rhythm, respiratory-speech coupling, unvoiced consonant dynamics
- `glottal.py` (10 dims) — vocal fold, breathiness, tremor features

**Data flow**: Audio -> 15s chunks with 5s overlap -> per-chunk feature extraction (4 branches) -> per-branch StandardScaler + optional PCA -> concatenated 189-dim vector -> sklearn classifier (SVM/RF/LR/GB). Subject-level predictions use majority voting across chunks.

**Key modules**:
- `src/config.py` — All hyperparameters as dataclasses (`PipelineConfig` is the top-level config)
- `src/data_loader.py` — Dataset scanning (MDVR-KCL, Figshare, UCI), audio preprocessing, segmentation, augmentation, LOSO split generation
- `src/simple_classifier.py` — `SimpleClassifier` wrapping sklearn pipelines (StandardScaler + PCA + classifier). Contains `loso_cv_simple()`, `loso_cv_tuned()`, and `compare_classifiers()`
- `src/train.py` — `FeatureCache` for disk caching of extracted features, `Trainer` for the PyTorch multitask model (not the primary approach)
- `src/evaluate.py` — `Evaluator` for metrics and plot generation
- `src/model/` — PyTorch `MultiTaskPDModel` with attention fusion (`fusion.py`, `multitask.py`) — experimental, sklearn classifiers are the primary approach

**Outputs** go to `outputs/` (gitignored): `classifier.pkl`, confusion matrices, ROC curves, biomarker importance plots. Experiment 7 outputs go to `outputs/experiment7_italian_pvs/`.

## Datasets

Stored in `data/` (gitignored). Four datasets:
- **MDVR-KCL**: 73 WAV recordings, 37 subjects (16 PD, 21 HC)
- **Italian PVS**: 61 subjects (~half PD, ~half HC), 831 chunks — best results (exp 7)
- **Figshare**: 81 sustained vowel recordings — used in multi-modal comparison (exp 4)
- **UCI Early Biomarkers**: Pre-extracted CSV features, 80 subjects — independent validation (exp 3)

## Key Design Decisions

- sklearn classifiers are used over the PyTorch multitask model because the datasets are too small for deep learning
- **Experiment 7 (best approach)**: Per-fold classifier selection via inner 3-fold stratified CV across 8 pre-configured classifiers (RF x2, GradientBoosting x3, LogisticRegression x2, SVM x1). Achieves 90%+ on Italian PVS
- Data augmentation (pitch shift, noise, formant shift) was tested but did not improve results — non-augmented data performs better
- `embeddings.py` uses lazy model loading (`lazy=True`) to skip 300MB wav2vec2 download when features are cached
- Feature caching is critical for iteration speed — cached features in `cache/` directory
- All config is centralized in `src/config.py` dataclasses
