# Spoken Digit Recognition

This project builds an end-to-end pipeline to recognize spoken digits (0–9) using the Free Spoken Digit Dataset (FSDD). Audio samples are processed into MFCC features, then classified with a trained SVM model. The system takes an audio input (a spoken digit) and outputs the predicted digit as text along with a confidence score. It includes dataset preparation, model training, evaluation, and a Gradio demo app for real-time testing with recorded or uploaded audio.


## Project Structure

                ├── app/
                │ └── app.py # Gradio demo (mic/file input → prediction)
                ├── src/
                │ ├── features.py # MFCC + delta feature extraction
                │ ├── train.py # Train and save SVM model
                │ └── infer.py # Run predictions on file/folder
                ├── download_fsdd.py # Download and organize dataset
                ├── data_fsdd/ # Data folder (created after download)
                ├── requirements.txt # Dependencies
                ├── model.joblib # Saved model after training
                └── README.md

---

## Setup

1. Create a virtual environment
      python -m venv .venv
    Windows
      .venv\Scripts\activate
    macOS/Linux
      source .venv/bin/activate

2. Install dependencies
    pip install -r requirements.txt

# Usage

```bash
1. Download dataset
   python download_fsdd.py

2. Train model
   python -m src.train
   # This trains an SVM on MFCC features, prints accuracy and classification report,
   # and saves the model as model.joblib.

3. Run inference
   # Evaluate on the full test set
   python -m src.infer data_fsdd/test

   # Evaluate a single file
   python -m src.infer data_fsdd/test/3_unknown_42.wav

4. Launch demo app
   python app/app.py
   # Open the URL shown in the terminal to test with mic or file uploads.


# Usage

1. Download dataset
    
    python download_fsdd.py

2. Train model
    
    python -m src.train

   This trains an SVM on MFCC features, prints accuracy and classification report, and saves the model as model.joblib.

3. Run inference

    Evaluate on the full test set:
        python -m src.infer data_fsdd/test

    Evaluate a single file:
        python -m src.infer data_fsdd/test/3_unknown_42.wav

4. Launch demo app
    python app/app.py

    Open the URL shown in the terminal to test with mic or file uploads.


# Approach

    1. Dataset preparation-
    The Free Spoken Digit Dataset (FSDD) was downloaded and split into training and test sets using a custom script. Each audio file was stored with a clear naming convention that encodes the digit and     speaker.

    2. Feature extraction-
    For each audio file, Mel-Frequency Cepstral Coefficients (MFCCs) were extracted. MFCCs capture the spectral and temporal characteristics of speech and are widely used in speech recognition tasks.

    3. Model training-
    A Support Vector Machine (SVM) with an RBF kernel was trained on the MFCC features. Data was normalized using StandardScaler, and an 80/20 train-test split ensured a fair evaluation.

    4. Evaluation-
    The trained model was evaluated on the test set, achieving high accuracy. An additional inference script was created to predict labels for new audio files or whole folders and display confidence scores.

    5. Demo application
    A Gradio-based interface was built to allow real-time testing. Users can record or upload their own audio of spoken digits, and the model predicts the digit with a confidence score.


# Results

    Training split (80/20 stratified)
    Accuracy: ~99.0%

    Held-out test set (300 files)
    Accuracy: ~98.3%
