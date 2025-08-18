import numpy as np
import librosa

def extract_features(y, sr, n_mfcc=13):
    # mono
    if y.ndim == 2:
        y = librosa.to_mono(y.T)

    # ensure we have enough samples for a few frames
    n_fft = 1024
    hop = 256
    min_frames = 5
    min_len = n_fft + (min_frames - 1) * hop
    if len(y) < min_len:
        y = np.pad(y, (0, min_len - len(y)))

    # light trim to drop leading and trailing silence
    y, _ = librosa.effects.trim(y, top_db=30)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop)
    n_frames = mfcc.shape[1]

    # choose a valid odd width not exceeding n_frames
    if n_frames < 3:
        d1 = np.zeros_like(mfcc)
        d2 = np.zeros_like(mfcc)
    else:
        width = min(9, n_frames if n_frames % 2 == 1 else n_frames - 1)
        width = max(3, width)
        d1 = librosa.feature.delta(mfcc, width=width)
        d2 = librosa.feature.delta(mfcc, order=2, width=width)

    feat = np.vstack([mfcc, d1, d2])
    return np.mean(feat, axis=1).astype(np.float32)
