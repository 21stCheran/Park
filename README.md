# Parkinson's detection from Italian speech

Small ML project — classifying Parkinson's disease vs healthy controls from speech recordings on the Italian PVS dataset. Final LOSO subject accuracy is **91.8% (56/61)** using a soft-voting ensemble of RandomForest + GradientBoosting + ExtraTrees on top of four feature families.

## Setup

```
conda activate PD
pip install -r requirements.txt
```

Python 3.10+, recent torch / transformers. GPU is used automatically for the wav2vec2 pass when CUDA is available, otherwise it falls back to CPU.

## Run it

```
python train_italian.py
```

First run takes about an hour because wav2vec2 has to extract embeddings for every recording. After that the features are cached under `cache/` and re-runs are roughly half a minute. Everything lands in `outputs/italian_pvs_model/`: trained pickle, confusion matrix, ROC curve, per-subject CSV, biomarker importance plot, severity regression scatter, and a couple of summary metric files.

## What it does

For every recording I extract four kinds of features and concatenate them after per-branch standardization:

- classical acoustic stuff: MFCCs, jitter, shimmer, HNR, formants, prosody (mostly via Praat)
- a wav2vec2 base embedding, mean-pooled across time and reduced to 50 dims with PCA
- articulatory timing: pause patterns, syllable rate, rhythm, respiratory-speech coupling
- glottal: glottal flow features, breathiness, 3-12 Hz vocal tremor

Then a soft-voting ensemble (RandomForest + GradientBoosting + ExtraTrees) does the actual classification. Each subject has multiple recordings (reading, DDK, sustained vowels), so chunk-level predictions are aggregated to a subject decision with confidence-weighted averaging. Evaluation is leave-one-subject-out cross-validation.

One thing worth flagging: when I ran permutation importance and a single-branch ablation, the classical acoustic branch is doing almost all the work. On its own it gets 97.6% balanced accuracy. The wav2vec2 embedding, articulatory, and glottal branches each contribute under 1.1% of the model's sensitivity. So the four-branch setup ended up being more of an ablation study than a fusion that strictly needed everything.

## Dataset

Italian PVS — *Italian Parkinson's Voice and Speech* (Dimauro et al., IEEE DataPort, 2019). 61 subjects across young healthy controls, elderly healthy controls, and PD patients; about 16 recordings per subject across reading passages, DDK, and sustained vowels (/a/, /e/, /i/, /o/, /u/).

The audio sits under `data/italian_pvs/` in the original distribution's folder layout.

## Caveats

Severity regression is included for completeness, but Italian PVS doesn't ship per-subject Hoehn & Yahr scores so all PD subjects are labelled severity = 2.0 and the regression is essentially predicting a constant. The metric files reflect that.

## References

- Dimauro, G., Di Nicola, V., Bevilacqua, V., Caivano, D., Girardi, F. (2017). Assessment of speech intelligibility in Parkinson's disease using a speech-to-text system. *IEEE Access*.
- Dimauro, G., Girardi, F. (2019). *Italian Parkinson's Voice and Speech.* IEEE DataPort.
- Baevski, A., Zhou, H., Mohamed, A., Auli, M. (2020). wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations. *NeurIPS*.
