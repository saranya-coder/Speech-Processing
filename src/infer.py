import os
import glob
import numpy as np
import soundfile as sf
from joblib import load
from src.features import extract_features

class DigitClassifier:
    def __init__(self, model_path="model.joblib"):
        self.model = load(model_path)

    def predict_file(self, wav_path: str):
        y, sr = sf.read(wav_path)
        feat = extract_features(y, sr).reshape(1, -1)
        pred = int(self.model.predict(feat)[0])
        conf = float(np.max(self.model.predict_proba(feat)[0]))
        return pred, conf

def parse_true_label_from_name(path: str):
    """ expects names like 7_unknown_12.wav """
    try:
        return int(os.path.basename(path).split("_")[0])
    except Exception:
        return None

def pretty_print(file_path: str, pred: int, conf: float, true_label: int | None):
    print(f"File: {file_path}")
    print(f"Predicted digit: {pred}")
    print(f"Confidence: {conf*100:.2f}%")
    if true_label is not None:
        ok = "correct" if pred == true_label else "wrong"
        print(f"True label: {true_label}  Result: {ok}")
    print()

def run_on_path(path: str):
    clf = DigitClassifier()

    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "*.wav")))
        if not files:
            print("No wav files found in the folder")
            return
        correct = 0
        total = 0
        for f in files:
            pred, conf = clf.predict_file(f)
            true_label = parse_true_label_from_name(f)
            pretty_print(f, pred, conf, true_label)
            if true_label is not None:
                total += 1
                if pred == true_label:
                    correct += 1
        if total > 0:
            print(f"Folder summary")
            print(f"Files evaluated: {total}")
            print(f"Accuracy: {correct/total*100:.2f}%")
        return

    if not os.path.isfile(path):
        print("File not found")
        return

    pred, conf = clf.predict_file(path)
    true_label = parse_true_label_from_name(path)
    pretty_print(path, pred, conf, true_label)

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python -m src.infer <wav file or folder>")
        raise SystemExit(1)
    run_on_path(sys.argv[1])
