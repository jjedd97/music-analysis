# chart_data.py - Generate some random charts comparing liked vs disliked vs neutral songs optional 
# These charts may not make the most sense musically 
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

from train import SongLabel

# ---------------------------
# Step 1: Prepare the data
# ---------------------------

# Load labeled data
training_df = pd.read_csv('./output/song_analysis_supervised.csv')


# Auto-detect MFCC columns
mfcc_cols = [col for col in training_df.columns if col.startswith("mfcc_")]

# Create mfcc_mean if it doesn't exist
if "mfcc_mean" not in training_df.columns:
    training_df["mfcc_mean"] = training_df[mfcc_cols].mean(axis=1)

# Create charts directory
charts_dir = "./charts"
os.makedirs(charts_dir, exist_ok=True)

# ---------------------------
# Step 2: Helper to save plots
# ---------------------------

def save_plot(filename):
    filepath = os.path.join(charts_dir, filename)
    plt.savefig(filepath, bbox_inches="tight")
    plt.close()
    print(f"Saved: {filepath}")

sns.set(style="whitegrid")

# ---------------------------
# Step 3: Plot & Save
# ---------------------------

# Tempo
plt.figure(figsize=(10, 6))
sns.boxplot(x='label', y='tempo', data=training_df)
plt.title('Tempo Comparison: Liked vs Disliked vs Neutral Songs')
save_plot("tempo_comparison.png")

# Centroid
plt.figure(figsize=(10, 6))
sns.boxplot(x='label', y='centroid', data=training_df)
plt.title('Spectral Centroid Comparison')
save_plot("centroid_comparison.png")

# RMS
plt.figure(figsize=(10, 6))
sns.boxplot(x='label', y='rms', data=training_df)
plt.title('RMS Comparison')
save_plot("rms_comparison.png")

# MFCC mean
plt.figure(figsize=(10, 6))
sns.boxplot(x='label', y='mfcc_mean', data=training_df)
plt.title('MFCC Mean Comparison')
save_plot("mfcc_mean_comparison.png")


# ---------------------------
# Helper: radar plot function
# ---------------------------
def radar_chart(values_dict, title, filename):
    labels = list(values_dict.keys())
    values = np.array(list(values_dict.values()))

    N = len(labels)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    values = np.concatenate((values, [values[0]]))
    angles += angles[:1]

    plt.figure(figsize=(8, 8))
    ax = plt.subplot(111, polar=True)

    ax.plot(angles, values, linewidth=2)
    ax.fill(angles, values, alpha=0.25)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_title(title, fontsize=14)

    plt.tight_layout()
    plt.savefig(f"charts/{filename}.png")
    plt.close()


# ---------------------------
# MFCC Radar Chart
# ---------------------------
mfcc_cols = [c for c in training_df.columns if c.startswith("mfcc_")]

def plot_prefix_radar_for_label(training_df, prefix_cols, label, title, filename):
    prefix_mean = training_df[training_df["label"] == label][prefix_cols].mean()
    radar_chart(
        prefix_mean.to_dict(),
        title,
        filename
    )

for label in SongLabel:
    plot_prefix_radar_for_label(
        training_df,
        mfcc_cols,
        label.value,
        f"MFCC Averages – {label.value.capitalize()} Songs",
        f"mfcc_{label.value}",
    )

# ---------------------------
# Chroma Radar Chart
# ---------------------------
chroma_cols = [c for c in training_df.columns if c.startswith("chroma_")]

for label in SongLabel:
    plot_prefix_radar_for_label(
        training_df,
        chroma_cols,
        label.value,
        f"Chroma Averages – {label.value.capitalize()} Songs",
        f"chroma_{label.value}",
    )

print("Radar charts saved in ./charts/")