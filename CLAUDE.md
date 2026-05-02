# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Parkinson's Disease detection from speech recordings using sklearn classifiers. Extracts four feature branches from audio, concatenates them, and classifies PD vs healthy controls. Primary metric: Leave-One-Subject-Out (LOSO) cross-validation accuracy.

**Best Results (Deployable Models):**
- **Italian PVS: 90.2% accuracy** (55/61 subjects) — RF+GB+ET ensemble
- **MDVR-KCL: 83.8% accuracy** (31/37 subjects) — SVM (RBF)

## Environment

- Conda environment: `conda activate PD`
- Install: `pip install -r requirements.txt`
- Python with PyTorch + CUDA (falls back to CPU)

## Running

```bash
python run_pipeline.py              # Default experiments (1-4)
python run_pipeline.py --exp 7      # Tuned LOSO on Italian PVS (90.2%, best results)
python run_pipeline.py --exp 8      # Optimization sweep (PCA × classifier × aggregation)
python run_pipeline.py --exp 9      # K-fold comparison (LOSO vs 5-fold vs 10-fold)
python run_pipeline.py --exp 10     # Final models + all plots + UCI validation
python run_pipeline.py --exp 8 9 10 # All optimization experiments
python run_pipeline.py --exp 1 2    # Multiple experiments (1 and 2)

# Legacy experiments (still work)
python run_pipeline.py --exp 1      # MDVR classifiers + plots
python run_pipeline.py --exp 2      # LOSO CV on MDVR (primary metric)
python run_pipeline.py --exp 5      # Cross-dataset comparison
python run_pipeline.py --exp 6      # Augmented subjects + ensemble
```

First run takes ~1 hour (wav2vec2 extraction). Subsequent runs ~14 seconds (features cached in `cache/`).

## Architecture

The pipeline is a single-script orchestration (`run_pipeline.py`) calling into `src/` modules:

**Feature extraction** (`src/feature_extraction/`): Four parallel branches, each producing a fixed-dim vector per audio chunk:
- `classical.py` (109 dims) — MFCC, jitter, shimmer, HNR, formants via librosa + parselmouth
- `embeddings.py` (768 dims -> PCA 50) — wav2vec2 mean-pooled embeddings via transformers
- `articulatory.py` (20 dims) — pause rate, syllable rate, rhythm, respiratory-speech coupling, unvoiced consonant dynamics
- `glottal.py` (10 dims) — vocal fold, breathiness, tremor features

**Data flow**: Audio -> 15s chunks with 5s overlap -> per-chunk feature extraction (4 branches) -> per-branch StandardScaler + optional PCA -> concatenated 189-dim vector -> sklearn classifier (SVM/RF/LR/GB/ET). Subject-level predictions aggregated across chunks (mean probability, confidence-weighted, or majority vote).

**Key modules**:
- `src/config.py` — All hyperparameters as dataclasses (`PipelineConfig` is the top-level config)
- `src/data_loader.py` — Dataset scanning (MDVR-KCL, Figshare, UCI), audio preprocessing, segmentation, augmentation, LOSO split generation
- `src/simple_classifier.py` — `SimpleClassifier` + all CV functions: `loso_cv_simple()`, `loso_cv_tuned()`, `stratified_group_kfold_cv()`, `optimization_sweep()`
- `src/feature_utils.py` — Shared feature loading (`load_cached_features`) and preprocessing (`prepare_features_fit/transform`)
- `src/train.py` — `FeatureCache` for disk caching of extracted features, `Trainer` for the PyTorch multitask model (not the primary approach)
- `src/evaluate.py` — `Evaluator` for metrics and plot generation
- `src/model/` — PyTorch `MultiTaskPDModel` with attention fusion (`fusion.py`, `multitask.py`) — experimental, sklearn classifiers are the primary approach

**Outputs** go to `outputs/` (gitignored):
- `outputs/italian_pvs_model/` — Italian PVS model (90.2%, RF+GB+ET ensemble) with all graphs
- `outputs/mdvr_kcl_model/` — MDVR-KCL model (83.8%, SVM) with all graphs
- `outputs/optimization_sweep/` — CSV results from Exp 8 optimization sweep

## Datasets

Stored in `data/` (gitignored). Four datasets:
- **Italian PVS**: 61 subjects (~half PD/HC), 831 chunks — **primary dataset (90.2%)**
- **MDVR-KCL**: 73 WAV recordings, 37 subjects (16 PD, 21 HC) — **English dataset (83.8%)**
- **Figshare**: 81 sustained vowel recordings — used in multi-modal comparison (exp 4)
- **UCI Early Biomarkers**: Pre-extracted CSV features, 80 subjects — independent validation (exp 3)

## Key Design Decisions

- sklearn classifiers used over PyTorch because datasets are too small for deep learning
- **Italian PVS best model**: RF+GB+ET soft voting ensemble (90.2% LOSO)
- **MDVR-KCL best model**: SVM (RBF, C=0.5) (83.8% LOSO)
- Cross-dataset transfer is limited (~65% accuracy) — models are language-specific
- Data augmentation (pitch shift, noise, formant shift) was tested but did not improve results
- `embeddings.py` uses lazy model loading (`lazy=True`) to skip 300MB wav2vec2 download when features are cached
- Feature caching is critical for iteration speed — cached features in `cache/` directory
- All config is centralized in `src/config.py` dataclasses
