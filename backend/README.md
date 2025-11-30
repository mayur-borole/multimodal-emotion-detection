# AI Avatar MMSA - Backend

This FastAPI backend loads the saved fusion model and TF-IDF vectorizer and exposes prediction endpoints for image, text, and audio, plus a WebSocket for live streaming.

Quick start (PowerShell):

```powershell
& .\venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
# Optional for improved features:
# pip install torch torchvision librosa soundfile
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

Endpoints:
- `POST /api/predict-text` - form field `text`
- `POST /api/predict-image` - file upload (image)
- `POST /api/predict-audio` - file upload (audio)
- `WebSocket /api/predict-live` - send JSON messages `{type, data}` where `data` is base64 for image/audio or raw text

Notes:
- CORS is enabled for development (allow-all). Restrict in production.
- The server will try to use `torch`/`torchvision` and `librosa` when available for better features; otherwise it falls back to lightweight extraction.
