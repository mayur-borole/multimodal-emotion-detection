# Multimodal Emotion Detection System

A comprehensive emotion detection application with 4 different modes built using Streamlit and Google Gemini AI.

## Features

### 1. 🎥 Live Camera Detection
- Real-time facial emotion recognition using your webcam
- Uses trained deep learning model (`live_emotion_model.h5`)
- Detects and tracks faces in real-time
- Press 'q' to quit, 's' to save screenshot

### 2. 📝 Text Analysis
- Analyze emotions in text using Google Gemini AI
- Supports 7 emotions: angry, disgust, fear, happy, neutral, sad, surprise
- Displays emotion with color visualization

### 3. 🎙️ Audio Recording
- Upload audio files for emotion analysis
- Placeholder for future Gemini audio support
- Suggestion: Use speech-to-text + text analysis

### 4. 🖼️ Image Upload
- Analyze emotions in uploaded images using Gemini Vision
- Detects facial expressions and overall mood
- Supports jpg, jpeg, png, webp formats

## Setup

### 1. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 2. Set Gemini API Key

You need a Google Gemini API key for modes 2, 3, and 4:

```powershell
# Get your API key from: https://makersuite.google.com/app/apikey
$env:GOOGLE_API_KEY='your-api-key-here'
```

Or set it permanently in Windows:
```powershell
[System.Environment]::SetEnvironmentVariable('GOOGLE_API_KEY', 'your-api-key-here', 'User')
```

### 3. Train the Model (for Live Detection)

```powershell
python train_live_emotion.py
```

This will create `models/live_emotion_model.h5`

## Running the App

```powershell
cd project
streamlit run app.py
```

The app will open in your browser at http://localhost:8501

## Usage

1. **Live Camera Mode**: Click "Start Live Detection" to launch the camera window
2. **Text Mode**: Type or paste text and click "Analyze Emotion"
3. **Audio Mode**: Upload audio file (Note: Currently shows placeholder)
4. **Image Mode**: Upload an image and click "Analyze Image"

## Emotions Detected

- 😠 **Angry** - Red
- 🤢 **Disgust** - Green
- 😨 **Fear** - Purple
- 😊 **Happy** - Yellow
- 😐 **Neutral** - White
- 😢 **Sad** - Blue
- 😲 **Surprise** - Orange

## Files

- `app.py` - Main Streamlit application
- `live.py` - Live emotion detection module
- `train_live_emotion.py` - Script to train the emotion detection model

## Notes

- Live mode requires a webcam and trained model
- Text and Image modes require Gemini API key
- Audio mode is a placeholder (Gemini audio support coming soon)
