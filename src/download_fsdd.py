# download_fsdd.py
from datasets import load_dataset, Audio
import os

train_dir = "data_fsdd/train"
test_dir  = "data_fsdd/test"
os.makedirs(train_dir, exist_ok=True)
os.makedirs(test_dir, exist_ok=True)

def save_split(split, out_dir):
    # Do NOT decode. We will grab the raw WAV bytes and write them.
    ds = load_dataset("mteb/free-spoken-digit-dataset", split=split)
    ds = ds.cast_column("audio", Audio(decode=False))

    n = 0
    for i, row in enumerate(ds):
        label   = row.get("label", 0)
        speaker = row.get("speaker", "unknown")
        audio   = row["audio"]

        # Prefer raw bytes if available
        wav_bytes = audio.get("bytes", None)
        if wav_bytes is None:
            # Fallback: read the file directly from the cached path
            # Some HF datasets give only a filename; in that case bytes is present.
            src_path = audio["path"]
            # Write the file as-is without decoding
            with open(src_path, "rb") as f:
                wav_bytes = f.read()

        filename = f"{label}_{speaker}_{i}.wav"
        with open(os.path.join(out_dir, filename), "wb") as f:
            f.write(wav_bytes)

        n += 1

    print(f"Saved {n} files to {out_dir}")

save_split("train", train_dir)
save_split("test",  test_dir)

print("Download complete. Files saved to data_fsdd/train and data_fsdd/test")
