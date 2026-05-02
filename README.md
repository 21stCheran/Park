# Parkinson's Disease Detection from Italian Speech

A speech-based Parkinson's disease classifier trained on the **Italian Parkinson's Voice and Speech (Italian PVS)** dataset. The pipeline extracts four complementary feature families from audio recordings, fuses them at the classifier input, and predicts PD vs healthy at the subject level.

| Metric                     | Value                                  |
| -------------------------- | -------------------------------------- |
| **LOSO Subject Accuracy**  | **91.8 % (56 / 61)**                   |
| Balanced Accuracy          | 91.0 %                                 |
| F1 (PD class)              | 0.894                                  |
| AUC-ROC                    | 0.922                                  |
| Classifier                 | RF + GradientBoosting + ExtraTrees ensemble |
| Subject aggregation        | Confidence-weighted mean of chunk probabilities |
| Cross-validation           | Leave-One-Subject-Out                  |

All evaluation is **subject-level**: every subject is held out in turn, the model is trained on the remaining 60, and chunk-level predictions for the held-out subject are aggregated to a single decision.

## Quick start

```bash
conda activate PD                   # or any Python 3.10+ environment
pip install -r requirements.txt

python train_italian.py             # End-to-end: features -> LOSO CV -> final model -> plots
```

First run takes ~1 hour because wav2vec2 has to extract embeddings for every recording. Subsequent runs reuse the on-disk feature cache and finish in **about 30 seconds**.

Outputs are written to `outputs/italian_pvs_model/` (see [Outputs](#outputs)).

## Pipeline

```
data/italian_pvs/                          (61 subjects, ~16 recordings each)
        |
        v
Audio preprocessing (resample 16 kHz, denoise, normalize, trim silence)
        |
        v
+---------------------------------------------------------------+
|                Four parallel feature branches                 |
+---------------------------------------------------------------+
| Classical acoustic     109 dims  MFCC, jitter, shimmer, HNR,  |
|                                  formants, prosody (Praat)    |
| wav2vec2 embeddings    768 dims  pre-trained transformer,     |
|                       (-> PCA 50) mean-pooled across time     |
| Articulatory timing     20 dims  pause/syllable/rhythm,       |
|                                  respiratory-speech coupling  |
| Glottal & breath        10 dims  glottal flow, breathiness,   |
|                                  3-12 Hz tremor microbursts   |
+---------------------------------------------------------------+
        |
        v
Per-branch StandardScaler + PCA on the embedding branch
        |
        v
Concatenated 189-dim feature vector
        |
        v
Soft-voting ensemble: RandomForest + GradientBoosting + ExtraTrees
        |
        v
Subject-level prediction (mean of chunk PD-probabilities)
```

## Why four feature branches?

The four branches were chosen to span the speech-production levels affected by Parkinson's disease:

| Branch         | Targets                                              |
| -------------- | ---------------------------------------------------- |
| Classical      | Phonation: jitter, shimmer, harmonics-to-noise ratio |
| wav2vec2       | Implicit features learned from large-scale speech    |
| Articulatory   | Motor timing: pauses, syllable rate, rhythm          |
| Glottal/breath | Laryngeal control, breathiness, vocal tremor (3-12 Hz) |

After training, each branch is evaluated for its actual contribution to the model via permutation importance and a branch-only ablation (zero out every other branch and re-predict).

### Headline finding: classical acoustic features dominate

`outputs/italian_pvs_model/biomarker_importance.png` shows the result:

| Rank | Branch       | Permutation importance | Branch-only balanced accuracy |
| ---- | ------------ | ---------------------- | ----------------------------- |
| 1    | Classical    | **98.4 %**             | **97.6 %**                    |
| 2    | Embedding    | 0.9 %                  | 50.0 %                        |
| 3    | Articulatory | 0.4 %                  | 50.0 %                        |
| 4    | Glottal      | 0.2 %                  | 55.3 %                        |

On Italian PVS, the **classical acoustic branch alone reaches 97.6 % balanced accuracy**, and shuffling that branch destroys nearly all of the model's discriminative power. The other three branches, despite being conceptually well-motivated, contribute almost nothing on this dataset. wav2vec2 in particular performs at chance when used in isolation, suggesting its broad-domain representations need fine-tuning to become PD-specific.

This is reported as the central empirical finding rather than hidden: a small dataset, well-engineered classical voice features, and a tree-based ensemble are sufficient — the deep self-supervised branch does not add meaningfully here.

## Repository layout

```
.
|-- train_italian.py               One entry point: end-to-end training + plots
|-- requirements.txt
|-- src/
|   |-- config.py                  All hyperparameters (dataclasses)
|   |-- data_loader.py             Dataset scanning, audio preprocessing, augmentation
|   |-- feature_utils.py           FeatureCache + per-branch normalization
|   |-- simple_classifier.py       Ensemble + LOSO CV
|   |-- utils.py
|   `-- feature_extraction/
|       |-- classical.py           109-dim acoustic features (Praat + librosa)
|       |-- embeddings.py          wav2vec2 embedding extraction
|       |-- articulatory.py        20-dim timing / rhythm / respiration
|       `-- glottal.py             10-dim glottal flow + tremor
|-- data/
|   `-- italian_pvs/               Audio recordings (Italian PVS distribution)
|-- cache/
|   `-- italian_pvs_*.npz          Per-chunk extracted features (built on first run)
`-- outputs/
    `-- italian_pvs_model/         Trained model + every plot and metric file
```

## Outputs

After running `python train_italian.py`, `outputs/italian_pvs_model/` contains:

| File                                            | Purpose                                                      |
| ----------------------------------------------- | ------------------------------------------------------------ |
| `italian_pvs_model.pkl` / `classifier.pkl`      | Trained ensemble + scalers + PCA, ready to load with joblib  |
| `confusion_matrix.png`                          | Subject-level confusion matrix from LOSO                     |
| `roc_curve.png`                                 | Subject-level ROC curve                                      |
| `metrics_summary.png`                           | Accuracy / Balanced Acc / F1 / AUC bar chart                 |
| `pd_vs_healthy_classification.png`              | Confusion matrix + PD-probability boxplot per true class     |
| `per_subject_results.png` / `.csv`              | Probability and prediction for every individual subject      |
| `classification_report.txt`                     | sklearn precision/recall/F1 report                           |
| `biomarker_importance.png`                      | Permutation importance + branch-only ablation per branch     |
| `interpretable_biomarker_output.csv` / `.txt`   | Same data as a table                                         |
| `severity_scatter.png` + `severity_regression_*` | Hoehn & Yahr regression for PD subjects (see note below)    |
| `classifier_usage.png`                          | Voting weights of the three ensemble members                 |

> **Severity regression note**: the Italian PVS distribution does not ship per-subject Hoehn & Yahr scores, so all PD subjects are labelled with a constant severity of 2.0. The regression therefore degenerates to predicting the mean and is included for completeness only.

## Dataset

This project uses the **Italian Parkinson's Voice and Speech** dataset (Dimauro et al., 2017; Dimauro and Girardi, 2019), distributed via IEEE DataPort:

- 61 subjects (~half PD, ~half HC), spanning young healthy controls, elderly healthy controls, and PD patients
- ~16 recordings per subject across reading passages, diadochokinetic tasks, and sustained vowels (/a/, /e/, /i/, /o/, /u/)

The audio files in this repository are placed under `data/italian_pvs/` following the original distribution's folder structure.

## Reproducing the results

```bash
# Default: feature extraction (cached) + LOSO CV + final model + all plots
python train_italian.py

# Skip the slow LOSO if you only want to refresh the trained model + biomarker plots
python train_italian.py --skip-loso

# Faster biomarker importance (fewer permutation repeats)
python train_italian.py --perm-repeats 5
```

GPU is used automatically for wav2vec2 embedding extraction when CUDA is available, and the script falls back to CPU silently otherwise. All randomness is seeded (`seed=42`).

## Citation / references

- Dimauro, G., Di Nicola, V., Bevilacqua, V., Caivano, D., & Girardi, F. (2017). *Assessment of speech intelligibility in Parkinson's disease using a speech-to-text system*. IEEE Access, 5, 22199-22208.
- Dimauro, G., & Girardi, F. (2019). *Italian Parkinson's Voice and Speech*. IEEE DataPort.
- Baevski, A. et al. (2020). *wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations*. NeurIPS.
