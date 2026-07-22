# Video Search App

An elegant, cinematic web dashboard built with Streamlit to search and summarize long video files using OpenAI's Whisper for high-accuracy speech transcription and FAISS-powered text search.

## Overview
The Video Search App allows users to upload video files, extract their transcripts, search for specific spoken words/sentences, preview the exact matching video segments inside a built-in player, and generate comprehensive summaries of the entire transcript.

## Features
- **Cinematic Web Interface**: A modern dark-themed dashboard styled with glassmorphism cards and smooth entrance animations.
- **Audio Extraction & Speech-to-Text**: Automatically extracts audio from uploaded videos and transcribes it using Whisper.
- **Fast Keyword Search**: Retrieve specific spoken video clips instantly by searching the transcript.
- **Interactive Playback**: Double-click or click results to jump to the exact timestamp in the media player.
- **Extractive Video Summarization**: Generate high-coherence transcript summaries using TF-IDF and sentence layout positioning.

## Project Structure
```
video-search-app/
├── src/
│   ├── main.py            # Streamlit application logic, layout, and search pipeline
│   ├── summary.py         # Advanced TF-IDF-based transcript summarization logic
│   └── logo.png           # Branding logo for the dashboard
├── videos/                # Location of video resources
├── output/                # Temporary artifacts (extracted wav, persistent pickle cache)
├── requirements.txt       # Python library dependencies
└── README.md              # Project documentation
```

## Installation

1. **System Requirements**: Make sure you have `ffmpeg` installed on your system path.
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Start the Streamlit application:
```bash
streamlit run src/main.py
```
This will launch a web browser window (typically on `http://localhost:8501`) containing the dashboard:
1. **Upload Video (Card 01)**: Drag and drop or upload an `.mp4`, `.mkv`, or `.avi` video, then click **Prepare Video**.
2. **Cinematic Preview (Card 02)**: Use the inline video player to play segments or view selections.
3. **Search & Summary (Card 03)**: Search terms inside the transcript to find exact clips or click **Generate Summary** to see a comprehensive text overview.