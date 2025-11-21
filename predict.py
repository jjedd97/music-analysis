import os
import pandas as pd
from train import extract_features  
import joblib  # for saving/loading model

NEW_DIR = "data/unknown"

start_time = os.times()

# Load new songs
new_files = [os.path.join(NEW_DIR, f) for f in os.listdir(NEW_DIR) if f.lower().endswith(".mp3")]

rows = []
for path in new_files:
    feat = extract_features(path)
    feat["song"] = os.path.basename(path)
    rows.append(feat)

df_new = pd.DataFrame(rows)
X_new = df_new.drop(columns=["song"])

# Load your previously trained model and scaler (or reuse from session)
clf = joblib.load("models/cat_music_classifier.pkl")      # RandomForestClassifier
scaler = joblib.load("models/cat_music_scaler.pkl")       # StandardScaler

X_new_scaled = scaler.transform(X_new)

# Predict
df_new["predicted_label"] = clf.predict(X_new_scaled)
df_new["like_probability"] = clf.predict_proba(X_new_scaled)[:, list(clf.classes_).index("like")]

# Sort by most likely liked
df_new_sorted = df_new.sort_values(by="like_probability", ascending=False)

print(df_new_sorted[["song", "predicted_label", "like_probability"]])

# Save results
df_new_sorted.to_csv("output/new_song_predictions.csv", index=False)
end_time = os.times()
print("Saved predictions to new_song_predictions.csv")
print(f"Prediction completed in {end_time.elapsed - start_time.elapsed} seconds")