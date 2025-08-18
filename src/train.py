# src/train.py
import os
import glob
import numpy as np
import soundfile as sf
import librosa
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
from joblib import dump
from src.features import extract_features

DATA_DIR = "data_fsdd/train"
TARGET_SR = 8000

def parse_label_from_name(fname: str) -> int:
    return int(os.path.basename(fname).split("_")[0])

def main():
    files = sorted(glob.glob(os.path.join(DATA_DIR, "*.wav")))
    if not files:
        raise RuntimeError(f"No wav files found in {DATA_DIR}")

    X, y = [], []
    for path in files:
        wav, sr = sf.read(path)
        if wav.ndim == 2:
            wav = librosa.to_mono(wav.T)
        if sr != TARGET_SR:
            wav = librosa.resample(wav, orig_sr=sr, target_sr=TARGET_SR)

        X.append(extract_features(wav, TARGET_SR))
        y.append(parse_label_from_name(path))

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    clf = make_pipeline(
        StandardScaler(with_mean=True, with_std=True),
        SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=42),
    )

    clf.fit(X_tr, y_tr)

    y_pr = clf.predict(X_te)
    acc = accuracy_score(y_te, y_pr)
    print(f"Accuracy: {acc:.4f}")
    print(classification_report(y_te, y_pr, digits=4))

    dump(clf, "model.joblib")
    print("Saved model.joblib")

if __name__ == "__main__":
    main()
