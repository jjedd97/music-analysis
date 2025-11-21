# train.py - Starter script for music analysis, builds a model to classify songs
# uses folders data/likeSongs, data/dislikeSongs and data/neutralSongs for training data
import os
import librosa
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import preprocessing
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
from enum import Enum



DATA_DIR = "data"

class SongLabel(Enum):
    LIKE = "like"
    DISLIKE = "dislike"
    NEUTRAL = "neutral"

LABELS = [member.value for member in SongLabel]

def extract_features(path):
    y, sr = librosa.load(path)
    
    # Tempo
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    
    # Timbre (MFCCs)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_mean = mfcc.mean(axis=1)
    
    # Brightness
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr).mean()
    
    # Harmony (chroma vectors)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    chroma_mean = chroma.mean(axis=1)
    
    # Loudness
    rms = librosa.feature.rms(y=y).mean()
    
    return {
        "tempo": tempo,
        "centroid": centroid,
        "rms": rms,
        **{f"mfcc_{i}": mfcc_mean[i] for i in range(13)},
        **{f"chroma_{i}": chroma_mean[i] for i in range(12)}
    }

# -------------------------------
# Scan /data for mp3 files in (like/dislike/neutral)Songs folders
# -------------------------------
def load_song_files():
    files = []
    for label in LABELS:
        dir_path = os.path.join(DATA_DIR, label + "Songs")
        if not os.path.isdir(dir_path):
            continue

        for f in os.listdir(dir_path):
            if f.lower().endswith(".mp3"):
                files.append({
                    "path": os.path.join(dir_path, f),
                    "song": f,
                    "label": label
                })
    return files


# -------------------------------
# Set up a supervised classification model and save results
# -------------------------------
def analyze():
    song_entries = load_song_files()

    if not song_entries:
        print("No mp3 files found in data/likeSongs, data/dislikeSongs, or data/neutralSongs.")
        return

    print(f"Found {len(song_entries)} songs. Extracting features...")

    rows = []
    for entry in song_entries:
        print(f"Processing: {entry['path']}")
        # Get features for songs
        feat = extract_features(entry["path"])
        feat["song"] = entry["song"]
        feat["label"] = entry["label"]
        rows.append(feat)

    df = pd.DataFrame(rows)
    print("\nExtracted features:")
    print(df.head())

    # ---------------------------
    # Supervised Classification
    # ---------------------------
    X = df.drop(columns=["song", "label"])
    y = df["label"]

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=0, stratify=y
    )

    # Scale inputs
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train classifier
    clf = RandomForestClassifier(
        n_estimators=300, 
        random_state=0,
        class_weight="balanced"
    )
    clf.fit(X_train_scaled, y_train)

    # Evaluate
    acc = clf.score(X_test_scaled, y_test)
    print(f"\n=== Test Accuracy: {acc:.3f} ===")

    # Feature importance
    importances = pd.Series(clf.feature_importances_, index=X.columns)
    important_sorted = importances.sort_values(ascending=False)

    print("\n=== Most Important Features ===")
    print(important_sorted.head(15))

    # Save per-song predictions
    df["predicted_label"] = clf.predict(scaler.transform(X))
    df["like_probability"] = clf.predict_proba(scaler.transform(X))[:, list(clf.classes_).index("like")]

    df.to_csv("output/song_analysis_supervised.csv", index=False)
    print("\nSaved results to output/song_analysis_supervised.csv")

    # save classifier and scaler for later use
    os.makedirs("models", exist_ok=True)
    joblib.dump(clf, "models/cat_music_classifier.pkl")
    joblib.dump(scaler, "models/cat_music_scaler.pkl")


if __name__ == "__main__":
    analyze()