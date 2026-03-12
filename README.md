# SociaLift Audio Analyzer

> **AI-powered speech coaching system** which is a part of the project SociaLift that analyzes audio quality, fluency, and delivery using machine learning, speech transcription, and LLM-generated feedback. Built to integrate directly and work natively with **Meta Quest 3**.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Demo](#demo)
- [Features](#features)
- [Project Structure](#project-structure)
- [How It Works](#how-it-works)
- [Code Usage](#code-usage)
- [API Reference](#api-reference)
- [Model Evaluation](#model-evaluation)
- [Meta Quest 3 Integration](#meta-quest-3-integration)
- [Installation](#installation)
- [Configuration](#configuration)

---

## 🧠 Overview

This system provides a real-time speech quality analysis pipeline designed for **entrepreneurship training and public speaking coaching**. It is purpose-built to run alongside **Meta Quest 3 VR experiences**, providing instant feedback on how well a user speaks during virtual presentations, pitches, or practice sessions.

The pipeline takes a raw audio recording (`.wav`) and returns:

- **Full transcript** (via OpenAI Whisper)
- **Acoustic quality score** (0–100) via a trained ML model
- **Fluency analysis** (fillers, stutters)
- **Final composite score**
- **Personalized coaching feedback** via Google Gemini 1.5 Flash

---

## 🎬 Demo

### 🖥️ Application UI

The SociaLift Audio Analyzer features a clean, coach-centric interface that guides users through their speech recording, analysis, and feedback loop.

| UI Frame 1 | UI Frame 2 | UI Frame 3 |
|:----------:|:----------:|:----------:|
| ![UI Frame 1](docs/UI_frame_1.png) | ![UI Frame 2](docs/UI_frame_2.png) | ![UI Frame 3](docs/UI_frame_3.png) |

---

### 🥽 Meta Quest 3 — VR Integration Demo

The system running live alongside a Meta Quest 3 VR session. The API receives audio streamed from the headset, processes it through the full pipeline, and returns real-time coaching feedback rendered in-headset.

![Meta Quest 3 VR Demo](docs/Demo_VR.jpeg)

---

## ✨ Features

| Feature | Description |
|--------|-------------|
| 🔊 **Acoustic Analysis** | 36 handcrafted audio features (F0, MFCCs, spectral, RMS, ZCR, HNR) |
| 🤖 **ML Scoring** | XGBoost / LightGBM regressor trained on augmented speech data |
| 📝 **Speech-to-Text** | OpenAI Whisper (`base` model) for accurate transcription |
| 💬 **Fluency Detection** | Filler words (`um`, `uh`, `like`, etc.) and stutter detection |
| 🌐 **Grammar Check** | LanguageTool API for speech-aware grammar issues |
| 🔥 **AI Coaching** | Google Gemini 1.5 Flash for constructive improvement tips |
| 🌐 **REST API** | Flask-based `/analyze` endpoint for easy VR integration |
| 🥽 **Meta Quest 3 Ready** | Designed to stream audio from Quest 3 and return feedback in real time |

---

## 📁 Project Structure

```
enterpreaneurship/
│
├── src/
│   ├── main.py              # Core pipeline: features, STT, fluency, scoring, Gemini
│   ├── processing.py        # Dataset builder: feature extraction + audio augmentation
│   ├── grammer.py           # Grammar & fluency analyzer (LanguageTool API)
│   ├── convert.py           # MP3 → WAV audio converter (pydub)
│   ├── app.py               # Flask REST API server
│   ├── main.ipynb           # Prototype notebook: Whisper + stutter detection + LLM
│   ├── train.ipynb          # Model training: XGBoost + LightGBM on augmented dataset
│   └── visualise.ipynb      # Data visualization + model evaluation plots
│
├── audios/                  # Training audio files (MP3 + WAV, male/female speakers)
│   ├── 1-M.wav, 1-W.wav    # Speaker samples
│   └── ... (7 unique speakers × 5 quality levels = 35 samples + augmented)
│
├── augmented_audios/        # Temporarily generated degraded audio variants
│
├── dataset/
│   └── speech_dataset_regression.csv   # Extracted features + quality scores
│
├── models/
│   ├── speech_quality_xgb_model.pkl       # Trained XGBoost model (~2.3MB)
│   └── speech_quality_lightbgm_model.pkl  # Trained LightGBM model (~800KB)
│
├── .env                     # API keys (GEMINI_API_KEY)
├── requirements.txt         # Python dependencies
└── README.md
```

---

## ⚙️ How It Works

### Pipeline Flow

```
Audio Input (.wav)
       │
       ▼
┌─────────────────────┐
│  Feature Extraction  │  ← librosa: F0, MFCCs, spectral, RMS, ZCR, HNR
└─────────────────────┘
       │
       ▼
┌─────────────────────┐
│  ML Score (0–100)   │  ← XGBoost Regressor (trained on 3535 samples)
└─────────────────────┘
       │
       ▼
┌─────────────────────┐
│  Whisper Transcribe │  ← OpenAI Whisper Base
└─────────────────────┘
       │
       ▼
┌─────────────────────┐
│  Fluency Analysis   │  ← Filler word count + segment-based stutter detection
└─────────────────────┘
       │
       ▼
┌─────────────────────┐
│  Final Score        │  ← Weighted: 0.5 × ML + 0.5 × Fluency − penalties
└─────────────────────┘
       │
       ▼
┌─────────────────────┐
│  Gemini Feedback    │  ← LLM coaching: tips, daily routine, motivational close
└─────────────────────┘
```

### Data Augmentation

The dataset is built from **7 original speaker recordings** (male + female). Each is augmented to **5 quality levels**:

| Level    | Intensity | Score |
|----------|-----------|-------|
| Original | —         | 100   |
| Mild     | 0.25      | 75    |
| Moderate | 0.50      | 50    |
| Heavy    | 0.75      | 25    |
| Extreme  | 1.00      | 0     |

Augmentation techniques: **tremor injection, volume reduction, Gaussian noise, random silence pauses**.

A synthetic expansion factor of **100×** inflates the dataset to **3,535 samples** total for robust model training.

---

## 💻 Code Usage

### 1. Run the Full Pipeline (Programmatic)

```python
from src.main import run_pipeline

results = run_pipeline(
    audio_path="path/to/speech.wav",
    model_path="models/speech_quality_xgb_model.pkl",
    gemini_api_key="YOUR_GEMINI_API_KEY"
)

print("Transcript:   ", results['transcript'])
print("ML Score:     ", results['ml_score'])
print("Fluency:      ", results['fluency_report'])
print("Stutters:     ", results['stutters'])
print("Final Score:  ", results['final_score'])
print("Feedback:\n",    results['gemini_feedback'])
```

### 2. Run the Flask API Server

```bash
cd src/
export GEMINI_API_KEY=your_key_here
python app.py
# Server starts at http://0.0.0.0:8000
```

### 3. Analyze Audio via REST API

```bash
curl -X POST http://localhost:8000/analyze \
  -F "file=@recording.wav"
```

**Response JSON:**

```json
{
  "transcript": "Today I want to tell you...",
  "ml_score": 85.4,
  "fluency_report": {
    "fluency_score": 90.0,
    "total_fillers": 2,
    "filler_breakdown": {"um": 1, "like": 1},
    "total_stutters": 0
  },
  "stutters": [],
  "final_score": 82.5,
  "gemini_feedback": "Great delivery! Here are 3 tips to improve..."
}
```

### 4. Build the Dataset

```bash
cd src/
python processing.py
# Processes audios/ → generates dataset/speech_dataset_regression.csv
```

### 5. Convert MP3 to WAV

```python
from src.convert import convert_mp3_to_wav

convert_mp3_to_wav("audios/1-W.mp3", "audios/1-W.wav")
```

### 6. Fluency Analysis Only

```python
from src.grammer import speech_fluency_analyzer

result = speech_fluency_analyzer("Um I just wanted to uh say that...")
print(result['fluency_score'])      # e.g., 85.0
print(result['filler_breakdown'])   # {'um': 1, 'uh': 1}
```

---

## 🌐 API Reference

### `POST /analyze`

**Endpoint:** `http://localhost:8000/analyze`

| Parameter | Type      | Description              |
|-----------|-----------|--------------------------|
| `file`    | form-data | `.wav` audio file to analyze |

**Returns:** JSON with keys: `transcript`, `ml_score`, `fluency_report`, `stutters`, `final_score`, `gemini_feedback`

---

## 📊 Model Evaluation

Models were trained on **3,535 samples** (original + augmented) with an 80/20 train/test split, on **36 acoustic features**.

### Results from `train.ipynb` & `visualise.ipynb`

| Model        | Test R² Score | RMSE  |
|--------------|--------------|-------|
| **XGBoost**  | **0.9724**   | **5.48** |
| **LightGBM** | **0.9724**   | —     |

Both models achieve **~97.2% explained variance** on the held-out test set, demonstrating excellent regression performance for speech quality scoring.

> Dataset Size: **3,535 total samples** (35 original × 100 synthetic variants + score jitter)  
> Features Used: **36 acoustic features** (F0 stats, MFCCs×12, spectral, energy, HNR, flatness)

---

### 📈 Quality Score Distribution

Distribution of quality scores across the full augmented dataset (bimodal peaks at 0 and 100 reflect clean vs. extreme degradation anchors):

![Quality Score Distribution](docs/eval_plot_1.png)

---

### 🔥 Feature Correlation Heatmap

Pearson correlation matrix across all 36 acoustic features + quality score. Strong inter-MFCC correlations are visible; `quality_score` shows moderate correlation with energy and spectral features:

![Feature Correlation Heatmap](docs/eval_plot_2.png)

---

### 🎯 XGBoost Regression Fit

Predicted vs. Actual quality scores on the held-out test set. The tight clustering around the diagonal (dashed red) confirms the model's high fidelity across all 5 quality tiers:

**R² = 0.97 | RMSE = 5.48**

![XGBoost Regression Fit](docs/eval_plot_3.png)

---

### Feature Distribution

The dataset covers 5 degradation levels across all speakers:
- `none` (score = 100): Clean reference audio
- `mild` (score ≈ 75): Minor tremor, slight volume dip
- `moderate` (score ≈ 50): Moderate noise + pauses
- `heavy` (score ≈ 25): Heavy degradation
- `extreme` (score ≈ 0): Severely degraded speech

### Live Prediction Example (from `train.ipynb`)

```
Input: converted_stutter2.wav
Predicted speech quality score: 82.53 / 100
```

---

### 🖥️ Sample Real-Time Output

The screenshot below shows the model in action — a real-time terminal log from a live session with the Meta Quest 3, including Whisper transcription, ML scoring, fluency analysis, and Gemini-generated coaching feedback:

![Sample Real-Time Output Log](docs/Sample_output.jpeg)

---

## 🥽 Meta Quest 3 Integration

This project is **specifically developed to directly integrate and work with Meta Quest 3**. The system is designed to:

1. **Receive audio** streamed from the Quest 3 microphone in real time
2. **Process speech** through the full pipeline (acoustic scoring → STT → fluency → Gemini)
3. **Return feedback** as JSON to be rendered inside the VR environment (overlay text, score panels, coaching voice)

### Integration Architecture

```
[Meta Quest 3]
     │  audio stream (WAV/PCM)
     ▼
[Flask API :8000]  ←── POST /analyze
     │
     ▼
[Pipeline: Whisper + XGBoost + Gemini]
     │
     ▼
[JSON Response]
     │  score + feedback
     ▼
[Meta Quest 3 HUD / Overlay]
```

### Quick Integration (Quest 3 Side)

From your Unity / Unreal / WebXR Quest app, stream recorded audio to:

```
POST http://<server-ip>:8000/analyze
Content-Type: multipart/form-data
Body: file=<audio.wav binary>
```

Parse the returned `final_score` and `gemini_feedback` fields to drive in-headset UI.

---

## 🛠 Installation

```bash
# Clone the repository
git clone <repo-url>
cd enterpreaneurship

# Install dependencies
pip install -r requirements.txt

# Install OpenAI Whisper from source
pip install git+https://github.com/openai/whisper.git

# Install additional dependencies
pip install -r requirements.txt
```

---

## 🔧 Configuration

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_google_gemini_api_key_here
```

Or export as an environment variable:

```bash
export GEMINI_API_KEY=your_key_here
```

---

## 📝 Notes

- Audio files must be `.wav` format for the pipeline. Use `convert.py` for MP3 conversion.
- The Whisper `base` model is used by default; swap to `medium` or `large` for higher transcription accuracy.
- The `/analyze` endpoint loads the XGBoost model at startup for fast inference.
- The Gemini feedback prompt can be customized in `src/main.py` under `gemini_feedback()`.

---

*Developed to directly integrate and work with **Meta Quest 3** for immersive speech coaching in VR.*
