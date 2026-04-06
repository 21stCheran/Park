# Parkinson's Disease Detection from Speech

A machine learning pipeline that detects Parkinson's disease by analyzing speech recordings. Uses four complementary feature extraction approaches combined with sklearn classifiers.

**Best result: 81.1% LOSO accuracy (30/37 subjects correct), AUC = 0.827**

## Quick Start

```bash
# 1. Set up environment
conda activate PD
pip install -r requirements.txt

# 2. Run the full pipeline (all experiments)
python run_pipeline.py

# 3. Or run specific experiments
python run_pipeline.py --exp 1      # Train model + generate all plots
python run_pipeline.py --exp 2      # LOSO cross-validation (primary metric)
python run_pipeline.py --exp 1 2    # Both (recommended)
python run_pipeline.py --exp 4      # Multi-modal comparison (MDVR + Figshare)
```

First run takes ~1 hour (wav2vec2 feature extraction). Subsequent runs take ~14 seconds (cached).

## Experiments

| Exp | What                                                            | Key Output                                                                                                   |
| --- | --------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| `1` | Train best classifier on MDVR-KCL, evaluate, generate all plots | `outputs/classifier.pkl`, confusion matrices, ROC, biomarker importance, severity scatter, branch comparison |
| `2` | LOSO cross-validation (37 folds) — primary accuracy metric      | `outputs/confusion_matrix_loso.png`, `outputs/roc_curve_loso.png`                                            |
| `3` | UCI dataset independent validation                              | Console output                                                                                               |
| `4` | Multi-modal: MDVR vs Figshare vs Combined vs Stacking           | `outputs/multimodal_comparison.png`                                                                          |

## Pipeline Architecture

```
Audio Recordings (MDVR-KCL: 73 files, 37 subjects)
         |
    Preprocessing (resample, denoise, normalize)
         |
    Segmentation (15s chunks, 5s overlap -> ~1,032 chunks)
         |
    Four Feature Branches (extracted in parallel):
    +-- Classical Acoustic (109 dims): MFCC, jitter, shimmer, HNR, formants
    +-- wav2vec2 Embeddings (768 dims -> PCA 50): pre-trained speech model
    +-- Articulatory Timing (12 dims): pauses, syllable rate, rhythm
    +-- Glottal/Breath (10 dims): vocal fold, breathiness, tremor
         |
    Per-Branch Normalization + PCA -> 181-dim feature vector
         |
    Sklearn Classifiers (SVM, RF, Logistic, GB)
         |
    Three Outputs:
    1. PD vs HC Classification (subject-level majority voting)
    2. Severity Score Regression (H&Y prediction, MAE = 0.48)
    3. Explainable Biomarker Ranking (permutation importance)
```

## Datasets

| Dataset                  | Samples                       | Subjects          | Task Type              | Used For               |
| ------------------------ | ----------------------------- | ----------------- | ---------------------- | ---------------------- |
| **MDVR-KCL**             | 73 recordings -> 1,032 chunks | 37 (16 PD, 21 HC) | Reading + spontaneous  | Main experiments       |
| **Figshare**             | 81 recordings                 | 81 (40 PD, 41 HC) | Sustained vowel "AH"   | Multi-modal comparison |
| **UCI Early Biomarkers** | 80 subjects                   | 80 (30 PD, 50 HC) | Pre-extracted features | Independent validation |

## Results

### LOSO Cross-Validation (Primary Metric)

| Classifier    | Accuracy          | Balanced Acc | AUC-ROC   |
| ------------- | ----------------- | ------------ | --------- |
| **SVM**       | **81.1% (30/37)** | **79.6%**    | **0.827** |
| Logistic      | 78.4% (29/37)     | 78.0%        | 0.789     |
| Random Forest | 78.4% (29/37)     | 77.2%        | 0.830     |

### Per-Branch Standalone Accuracy (LOSO)

| Branch       | Dims    | Standalone Accuracy |
| ------------ | ------- | ------------------- |
| Articulatory | 12      | 79.6% (30/37)       |
| Classical    | 109     | 78.0% (29/37)       |
| Embedding    | 768->50 | 70.8% (26/37)       |
| Glottal      | 10      | 67.0% (25/37)       |
| **Combined** | **181** | **81.1% (30/37)**   |
