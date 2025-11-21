# Music Analysis

This project tries to determine if a song will be liked based on other liked, disliked or neutral songs. 

mp3 files will need to be provided. Consider a tool like yt-dlp.

## Requirements

- Python 3.x (with `lzma` module support)

> **Note:** Some Python distributions may not include the `lzma` module by default. Ensure your Python installation supports `lzma` for full functionality.

## Installation

Clone the repository:

```bash
git clone https://github.com/yourusername/music-analysis.git
cd music-analysis
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage 
Start by adding mp3 data to the data folder. 
Folders for training:
    1. likeSongs: songs that are known to be enjoyed
    2. dislikeSongs: songs that are known to be disliked 
    3. neutralSongs: songs that are neither liked or disliked
    4. unknown: songs to predict if they will be liked 

Run train.py, this will output pkl files to the models directory
Run predict.py, this will output output/new_song_predictions.csv which include csv columns for: predicted_label, like_probability


## Bonus
There is some very basic chart generation that can be run with chart_data.py

