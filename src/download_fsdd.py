# This script downloads the Free Spoken Digit Dataset (FSDD) directly from Hugging Face
# and saves the audio files into local train/ and test/ folders.
# We store them as .wav files with filenames that include the label and speaker.
# These files will later be used for feature extraction and training.

from datasets import load_dataset, Audio
import os

# Define where to put the data
train_dir = "data_fsdd/train"
test_dir  = "data_fsdd/test"
os.makedirs(train_dir, exist_ok=True)
os.makedirs(test_dir, exist_ok=True)

def save_split(split, out_dir):
    """
    Download a split (train or test) of the dataset and save all .wav files locally.
    We don’t decode into arrays here — we just write out the raw .wav bytes.
    """
    # Load the dataset split from Hugging Face
    ds = load_dataset("mteb/free-spoken-digit-dataset", split=split)

    # Keep audio as raw (don’t automatically decode to numpy arrays)
    ds = ds.cast_column("audio", Audio(decode=False))

    n = 0
    for i, row in enumerate(ds):
        label   = row.get("label", 0)                # digit label (0–9)
        speaker = row.get("speaker", "unknown")      # speaker ID if available
        audio   = row["audio"]

        # Some rows have raw .wav bytes, others just a file path.
        wav_bytes = audio.get("bytes", None)
        if wav_bytes is None:
            # If no raw bytes, fall back to reading directly from the cached file path
            src_path = audio["path"]
            with open(src_path, "rb") as f:
                wav_bytes = f.read()

        # File format: <digit>_<speaker>_<index>.wav
        filename = f"{label}_{speaker}_{i}.wav"
        with open(os.path.join(out_dir, filename), "wb") as f:
            f.write(wav_bytes)

        n += 1

    print(f"Saved {n} files to {out_dir}")

# Save both splits
save_split("train", train_dir)
save_split("test",  test_dir)

print("Download complete. Files saved to data_fsdd/train and data_fsdd/test")
