# app/app.py
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import gradio as gr
import numpy as np
import soundfile as sf
import librosa
from joblib import load
from src.features import extract_features

TARGET_SR = 8000
model = load("model.joblib")

def _preprocess(y, sr):
    # mono
    if y.ndim == 2:
        y = librosa.to_mono(y.T)
    # resample to match training
    if sr != TARGET_SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=TARGET_SR)
        sr = TARGET_SR
    # keep the longest voiced segment
    intervals = librosa.effects.split(y, top_db=25)
    if len(intervals) > 0:
        start, end = max(intervals, key=lambda a: a[1] - a[0])
        y = y[start:end]
    # pre-emphasis and normalize
    y = librosa.effects.preemphasis(y)
    peak = np.max(np.abs(y)) if y.size else 0.0
    if peak > 0:
        y = y / peak
    # pad so feature deltas never fail
    n_fft, hop, min_frames = 1024, 256, 5
    min_len = n_fft + (min_frames - 1) * hop
    if len(y) < min_len:
        y = np.pad(y, (0, max(0, min_len - len(y))))
    return y, sr

def predict_text(file_path):
    if not file_path:
        return "", 0.0
    y, sr = sf.read(file_path)
    y, sr = _preprocess(y, sr)
    if y.size == 0:
        return "silence", 0.0
    feat = extract_features(y, sr).reshape(1, -1)
    pred = int(model.predict(feat)[0])
    conf = float(np.max(model.predict_proba(feat)[0]))
    return str(pred), round(conf, 4)

with gr.Blocks() as demo:
    gr.Markdown("# Spoken Digit Classifier")
    audio = gr.Audio(
        sources=["microphone", "upload"],
        type="filepath",
        label="Speak or upload a single digit"
    )
    out_digit = gr.Textbox(label="Prediction", interactive=False)
    out_conf = gr.Number(label="Confidence", interactive=False)
    gr.Button("Predict").click(predict_text, inputs=audio, outputs=[out_digit, out_conf])

if __name__ == "__main__":
    demo.launch()
