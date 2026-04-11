# Parkinson's Disease Detection from Speech

A machine learning pipeline that detects Parkinson's disease by analyzing speech recordings. Uses four complementary feature extraction approaches combined with sklearn classifiers.

**Best Results:**

- **Italian PVS: 90.2% LOSO accuracy** (55/61 subjects) — RF+GB+ET ensemble
- **MDVR-KCL: 83.8% LOSO accuracy** (31/37 subjects) — SVM (RBF)

## Quick Start

```bash
# 1. Set up environment
conda activate PD
pip install -r requirements.txt

# 2. Run the full pipeline (all experiments)
python run_pipeline.py

# 3. Or run specific experiments
python run_pipeline.py --exp 1      # Train model + generate all plots (MDVR)
python run_pipeline.py --exp 2      # LOSO cross-validation (MDVR)
python run_pipeline.py --exp 7      # Tuned LOSO on Italian PVS (best results)
python run_pipeline.py --exp 1 2    # Multiple experiments
```

First run takes ~1 hour (wav2vec2 feature extraction). Subsequent runs ~14 seconds (cached).
Experiment 7 takes ~20 minutes (per-fold inner CV on 61 subjects).

## Experiments

| Exp | What                                                            | Key Output                                                                                                   |
| --- | --------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| `1` | Train best classifier on MDVR-KCL, evaluate, generate all plots | `outputs/classifier.pkl`, confusion matrices, ROC, biomarker importance, severity scatter, branch comparison |
| `2` | LOSO cross-validation (37 folds) on MDVR-KCL                    | `outputs/confusion_matrix_loso.png`, `outputs/roc_curve_loso.png`                                            |
| `3` | UCI dataset independent validation                              | Console output                                                                                               |
| `4` | Multi-modal: MDVR vs Figshare vs Combined vs Stacking           | `outputs/multimodal_comparison.png`                                                                          |
| `5` | Cross-dataset comparison: MDVR vs Italian PVS                   | `outputs/cross_dataset_comparison.png`                                                                       |
| `6` | Augmented subjects + ensemble classifier                        | Console output                                                                                               |
| `7` | **Tuned LOSO on Italian PVS (best results, per-fold CV)**       | `outputs/experiment7_italian_pvs/` (confusion matrix, ROC, detailed metrics)                                 |

## Pipeline Architecture

```
Audio Recordings (MDVR-KCL: 73 files, 37 subjects | Italian PVS: 61 subjects)
         |
    Preprocessing (resample, denoise, normalize)
         |
    Segmentation (15s chunks, 5s overlap)
         |
    Four Feature Branches (extracted in parallel):
    +-- Classical Acoustic (109 dims): MFCC, jitter, shimmer, HNR, formants
    +-- wav2vec2 Embeddings (768 dims -> PCA 50): pre-trained speech model
    +-- Articulatory Timing (20 dims): pauses, syllable rate, rhythm, respiratory-speech coupling, unvoiced consonant dynamics
    +-- Glottal/Breath (10 dims): vocal fold, breathiness, tremor
         |
    Per-Branch Normalization + PCA -> 189-dim feature vector
         |
    Sklearn Classifiers (SVM, RF, Logistic, GB)
         |
    Three Outputs:
    1. PD vs HC Classification (subject-level majority voting)
    2. Severity Score Regression (H&Y prediction)
    3. Explainable Biomarker Ranking (ablation-based importance)
```

## Datasets

| Dataset                  | Samples                       | Subjects          | Task Type              | Used For                       |
| ------------------------ | ----------------------------- | ----------------- | ---------------------- | ------------------------------ |
| **Italian PVS**          | ~831 chunks                   | 61 (~half PD/HC)  | Reading + vowels + DDK | **Best results (exp 7)**       |
| **MDVR-KCL**             | 73 recordings -> 1,032 chunks | 37 (16 PD, 21 HC) | Reading + spontaneous  | Experiments 1-2                |
| **Figshare**             | 81 recordings                 | 81 (40 PD, 41 HC) | Sustained vowel "AH"   | Multi-modal comparison (exp 4) |
| **UCI Early Biomarkers** | 80 subjects                   | 80 (30 PD, 50 HC) | Pre-extracted features | Independent validation (exp 3) |

## Results

### Best Result: Italian PVS (Deployable Model)

| Metric            | Value                         |
| ----------------- | ----------------------------- |
| **LOSO Accuracy** | **90.2% (55/61)**             |
| Balanced Accuracy | 89.7%                         |
| F1-Score          | 87.5%                         |
| AUC-ROC           | 0.935                         |
| Classifier        | RF+GB+ET Soft Voting Ensemble |

### MDVR-KCL (English Dataset)

| Metric            | Value             |
| ----------------- | ----------------- |
| **LOSO Accuracy** | **83.8% (31/37)** |
| Balanced Accuracy | 83.5%             |
| Classifier        | SVM (RBF, C=0.5)  |

### Cross-Dataset Generalization

| Training Data | Test Data   | Accuracy |
| ------------- | ----------- | -------- |
| Italian PVS   | MDVR-KCL    | 64.9%    |
| MDVR-KCL      | Italian PVS | ~50-60%  |

_Models are language-specific; cross-dataset transfer is limited._

### Per-Branch Standalone Accuracy (MDVR LOSO)

| Branch       | Dims    | Standalone Accuracy |
| ------------ | ------- | ------------------- |
| Articulatory | 20      | ~80%                |
| Classical    | 109     | ~78%                |
| Embedding    | 768->50 | ~71%                |
| Glottal      | 10      | ~67%                |
| **Combined** | **189** | **83.8% (31/37)**   |
