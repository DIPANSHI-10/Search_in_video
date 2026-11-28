# AI-Powered Semantic Video Search & Summarization

An AI-powered video search application that transforms video content into searchable, meaningful information using speech recognition, semantic embeddings, and extractive text summarization.

<p align="center">
  <a href="https://search-in-video.streamlit.app/">
    <strong>🚀 Live Demo</strong>
  </a>
  &nbsp; | &nbsp;
  <a href="https://github.com/DIPANSHI-10/Search_in_video">
    <strong>📂 GitHub Repository</strong>
  </a>
</p>

---

## 📌 Overview

Finding specific information in long video recordings can be time-consuming, especially when users need to locate a particular discussion, statement, or topic.

**AI-Powered Semantic Video Search & Summarization** addresses this challenge by converting spoken video content into timestamped textual segments, enabling users to search for information based on meaning rather than relying only on exact keyword matches.

The application uses OpenAI Whisper for speech transcription, Sentence Transformers for semantic embeddings, and similarity-based retrieval to identify relevant video segments. It also generates concise summaries of video content using a TextRank-based extractive summarization approach.

## 🎯 Problem Statement

Traditional video players require users to manually navigate through lengthy recordings to find relevant information.

This project aims to simplify video exploration by providing:

- Automated speech transcription.
- Meaning-based search across video content.
- Timestamp-based identification of relevant segments.
- Interactive video playback.
- Automated extractive summarization.

## ✨ Key Features

- **Automated Speech Recognition:** Converts spoken video content into text using OpenAI Whisper.
- **Semantic Video Search:** Finds relevant content using sentence embeddings and cosine similarity.
- **Timestamp-Based Retrieval:** Identifies the start and end timestamps of relevant video segments.
- **Interactive Video Playback:** Allows users to explore video content through an integrated player.
- **AI-Based Summarization:** Generates concise summaries using a TextRank-based extractive approach.
- **Persistent Caching:** Stores prepared video segments and embeddings to reduce repeated processing.
- **User-Friendly Interface:** Provides an interactive web application built with Streamlit.

## 🧠 Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Web Framework | Streamlit |
| Speech Recognition | OpenAI Whisper |
| Semantic Embeddings | Sentence Transformers |
| Embedding Model | all-MiniLM-L6-v2 |
| Similarity Measurement | Cosine Similarity |
| Vector Indexing | FAISS (CPU) |
| Summarization | TextRank |
| Audio Processing | FFmpeg |
| Numerical Computing | NumPy |
| Deep Learning Framework | PyTorch |

## ⚙️ How It Works

The application follows a multi-stage processing pipeline:

1. **Video Upload:** The user uploads a video through the application interface.
2. **Audio Extraction:** FFmpeg extracts the audio from the uploaded video.
3. **Speech Transcription:** Whisper Small converts the extracted audio into text with timestamps.
4. **Text Segmentation:** Transcribed content is reorganized into meaningful sentence-based segments while preserving timestamps.
5. **Embedding Generation:** Sentence Transformers converts the textual segments into numerical vector representations.
6. **Semantic Retrieval:** User queries are converted into embeddings and compared against video segment embeddings using cosine similarity.
7. **Relevant Results:** The most relevant segments are retrieved with their corresponding timestamps.
8. **Video Summarization:** TextRank identifies important sentences and generates an extractive summary of the video transcript.

## 🏗️ Project Structure

```text
Search_in_video/
│
├── src/
│   ├── main.py
│   ├── summary.py
│   └── logo.png
│
├── requirements.txt
├── .gitignore
├── README.md
│
└── output/
    └── prepared_cache.pkl
```

*Note: The output directory and cache files are generated during application execution.*

## 🚀 Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/DIPANSHI-10/Search_in_video.git
```

### 2. Navigate to the Project Directory

```bash
cd Search_in_video
```

### 3. Install FFmpeg

FFmpeg must be installed and accessible through the system PATH.

Verify the installation:

```bash
ffmpeg -version
```

### 4. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
streamlit run src/main.py
```

The application will be available locally at:

```text
http://localhost:8501
```

## 💻 Application

Try the deployed application:

**[Launch AI-Powered Video Search](https://search-in-video.streamlit.app/)**

## 🔮 Future Improvements

- Support for additional video formats and larger video files.
- Enhanced hybrid retrieval combining lexical and semantic search.
- Improved summarization using advanced transformer-based models.
- Multilingual search and transcription enhancements.
- Video analytics and visual content understanding.
- Improved scalability and processing performance.

## 👩‍💻 Contributors

**Dipanshi Gaur**  
AI/ML and Semantic Search Implementation

**Mehwash**  
Project Collaboration and Development

---

<p align="center">
  <strong>Built with Python, Artificial Intelligence and Machine Learning.</strong>
</p>
