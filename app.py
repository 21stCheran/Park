"""
PD Voice Screener — Flask backend
Serves the frontend and runs MDVR-KCL model inference on uploaded audio.
"""

import os
import sys
import subprocess
import tempfile
import traceback

import joblib
import librosa
import numpy as np
from flask import Flask, jsonify, render_template, request
from pathlib import Path

# Project root
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_config
from src.feature_extraction import (
    ArticulatoryFeatureExtractor,
    ClassicalFeatureExtractor,
    GlottalFeatureExtractor,
    SpeechEmbeddingExtractor,
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB upload limit

MODEL_PATH = PROJECT_ROOT / "outputs" / "mdvr_kcl_model" / "mdvr_kcl_model.pkl"

# Lazy-loaded singletons
_model = None
_extractors = None


# ---------------------------------------------------------------------------
# Model / extractor loading
# ---------------------------------------------------------------------------

def _load_model():
    global _model
    if _model is None:
        data = joblib.load(MODEL_PATH)
        _model = {
            "classifier": data["classifier"],
            "scalers": data["scalers"],  # classical, articulatory, glottal, embedding, pca
        }
        print("[app] Model loaded from", MODEL_PATH)
    return _model


def _load_extractors():
    global _extractors
    if _extractors is None:
        import torch
        config = get_config()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[app] Initialising feature extractors on {device}")
        _extractors = {
            "config": config,
            "classical": ClassicalFeatureExtractor(config.classical, config.audio.sample_rate),
            "embedding": SpeechEmbeddingExtractor(config.embedding, device=device, lazy=True),
            "articulatory": ArticulatoryFeatureExtractor(config.articulatory, config.audio.sample_rate),
            "glottal": GlottalFeatureExtractor(config.glottal, config.audio.sample_rate),
        }
        print("[app] Extractors ready")
    return _extractors


# ---------------------------------------------------------------------------
# Audio helpers
# ---------------------------------------------------------------------------

def _convert_to_wav(raw_bytes: bytes, suffix: str = ".webm") -> str:
    """Convert browser audio (WebM/Opus/etc.) to 16 kHz mono WAV via ffmpeg."""
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(raw_bytes)
        src = f.name

    dst = src.replace(suffix, "_pd.wav")
    try:
        result = subprocess.run(
            ["ffmpeg", "-y", "-i", src, "-ar", "16000", "-ac", "1", "-f", "wav", dst],
            capture_output=True,
            timeout=60,
        )
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg: {result.stderr.decode()}")
        return dst
    finally:
        try:
            os.unlink(src)
        except OSError:
            pass


def _preprocess(audio: np.ndarray, config) -> np.ndarray:
    """Pre-emphasis → peak-normalise → trim silence."""
    if config.pre_emphasis > 0:
        audio = np.append(audio[0], audio[1:] - config.pre_emphasis * audio[:-1])
    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio / peak
    audio, _ = librosa.effects.trim(audio, top_db=30)
    return audio


def _chunk_audio(audio: np.ndarray, sr: int, chunk_dur: float = 15.0, overlap: float = 5.0):
    """Split into fixed-length chunks matching training distribution."""
    chunk_samples = int(chunk_dur * sr)
    hop_samples = int((chunk_dur - overlap) * sr)

    if len(audio) <= chunk_samples:
        return [audio]

    chunks = []
    pos = 0
    while pos + chunk_samples <= len(audio):
        chunks.append(audio[pos: pos + chunk_samples])
        pos += hop_samples

    # Tail segment if ≥ 3 s
    tail = audio[pos:]
    if len(tail) >= sr * 3:
        chunks.append(tail)

    return chunks or [audio]


# ---------------------------------------------------------------------------
# Feature extraction + inference
# ---------------------------------------------------------------------------

def _extract_features(chunk: np.ndarray, extractors: dict) -> dict:
    sr = extractors["config"].audio.sample_rate
    return {
        "classical": extractors["classical"].extract(chunk)["all"],
        "embedding": extractors["embedding"].extract(chunk, sr)["embedding"],
        "articulatory": extractors["articulatory"].extract(chunk)["all"],
        "glottal": extractors["glottal"].extract(chunk)["all"],
    }


def _apply_scalers(feats: dict, scalers: dict) -> np.ndarray:
    """Scale each branch, apply PCA to embeddings, concatenate → (1, 189)."""
    c = scalers["classical"].transform(feats["classical"].reshape(1, -1))
    a = scalers["articulatory"].transform(feats["articulatory"].reshape(1, -1))
    g = scalers["glottal"].transform(feats["glottal"].reshape(1, -1))
    e = scalers["embedding"].transform(feats["embedding"].reshape(1, -1))
    e = scalers["pca"].transform(e)
    return np.hstack([c, e, a, g])


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "audio" not in request.files:
        return jsonify({"error": "No audio uploaded"}), 400

    audio_bytes = request.files["audio"].read()
    if not audio_bytes:
        return jsonify({"error": "Empty audio file"}), 400

    # Determine content type to pick the right extension
    content_type = request.files["audio"].content_type or ""
    if "ogg" in content_type:
        suffix = ".ogg"
    elif "mp4" in content_type or "aac" in content_type:
        suffix = ".mp4"
    else:
        suffix = ".webm"

    wav_path = None
    try:
        wav_path = _convert_to_wav(audio_bytes, suffix=suffix)

        extractors = _load_extractors()
        audio_cfg = extractors["config"].audio
        audio, _ = librosa.load(wav_path, sr=audio_cfg.sample_rate, mono=True)
        audio = _preprocess(audio, audio_cfg)

        if len(audio) < audio_cfg.sample_rate:
            return jsonify({"error": "Recording too short — speak for at least 2 seconds"}), 400

        model = _load_model()
        clf = model["classifier"]
        scalers = model["scalers"]

        chunks = _chunk_audio(audio, audio_cfg.sample_rate)
        chunk_probs = []
        for chunk in chunks:
            try:
                feats = _extract_features(chunk, extractors)
                X = _apply_scalers(feats, scalers)
                prob = float(clf.predict_proba(X)[0, 1])
                chunk_probs.append(prob)
            except Exception as exc:
                print(f"[app] chunk error: {exc}")

        if not chunk_probs:
            return jsonify({"error": "Feature extraction failed — try a longer recording"}), 500

        pd_prob = float(np.mean(chunk_probs))
        prediction = "PD" if pd_prob >= 0.5 else "Healthy"
        confidence = pd_prob if pd_prob >= 0.5 else 1.0 - pd_prob

        return jsonify({
            "pd_probability": round(pd_prob, 4),
            "prediction": prediction,
            "confidence": round(confidence, 4),
            "n_chunks": len(chunk_probs),
        })

    except Exception as exc:
        traceback.print_exc()
        return jsonify({"error": str(exc)}), 500

    finally:
        if wav_path:
            try:
                os.unlink(wav_path)
            except OSError:
                pass


if __name__ == "__main__":
    print("[app] Pre-loading model...")
    _load_model()
    app.run(debug=False, host="0.0.0.0", port=5000, threaded=False)
