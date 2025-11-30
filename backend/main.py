import os
import io
import base64
import pickle
import logging
import numpy as np
from typing import Optional

from fastapi import FastAPI, UploadFile, File, Form, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware

from PIL import Image
import hashlib

app = FastAPI(title="AI Avatar MMSA - Backend")

# Configure logging to capture startup/shutdown details
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

# Enable CORS for frontend development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ROOT = os.getcwd()
MODEL_PATH = os.path.join(ROOT, "models", "fusion_model.pkl")
VECT_PATH = os.path.join(ROOT, "features", "tfidf_vectorizer.pkl")


def load_pickle(path):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with open(path, "rb") as f:
        return pickle.load(f)


try:
    model = load_pickle(MODEL_PATH)
    logger.info(f"Loaded fusion model from {MODEL_PATH}")
except Exception as e:
    model = None
    logger.warning(f"Warning: could not load fusion model: {e}")

try:
    vectorizer = load_pickle(VECT_PATH)
    logger.info(f"Loaded TF-IDF vectorizer from {VECT_PATH}")
except Exception as e:
    vectorizer = None
    logger.warning(f"Warning: could not load TF-IDF vectorizer: {e}")

# Optionally load modality-specific models (text/audio) if they exist
TEXT_MODEL_PATH = os.path.join(ROOT, 'models', 'text_model.pkl')
AUDIO_MODEL_PATH = os.path.join(ROOT, 'models', 'audio_model.pkl')
IMAGE_MODEL_PATH = os.path.join(ROOT, 'models', 'image_model.pkl')
text_model = None
audio_model = None
image_model = None
image_hash_map = None
image_feature_names = None
image_feature_matrix = None
try:
    if os.path.exists(TEXT_MODEL_PATH):
        text_model = load_pickle(TEXT_MODEL_PATH)
        logger.info(f"Loaded text model from {TEXT_MODEL_PATH}")
except Exception as e:
    text_model = None
    logger.warning(f"Warning: could not load text model: {e}")

try:
    if os.path.exists(AUDIO_MODEL_PATH):
        audio_model = load_pickle(AUDIO_MODEL_PATH)
        logger.info(f"Loaded audio model from {AUDIO_MODEL_PATH}")
except Exception as e:
    audio_model = None
    logger.warning(f"Warning: could not load audio model: {e}")

try:
    if os.path.exists(IMAGE_MODEL_PATH):
        image_model = load_pickle(IMAGE_MODEL_PATH)
        logger.info(f"Loaded image model from {IMAGE_MODEL_PATH}")
except Exception as e:
    image_model = None
    logger.warning(f"Warning: could not load image model: {e}")

# Load image exact-match hash map if available (for perfect matches)
try:
    HASH_MAP_PATH = os.path.join(ROOT, 'features', 'image_hash_map.pkl')
    if os.path.exists(HASH_MAP_PATH):
        image_hash_map = load_pickle(HASH_MAP_PATH)
        logger.info(f"Loaded image hash map with {len(image_hash_map)} entries")
except Exception as e:
    image_hash_map = None
    logger.warning(f"Warning: could not load image hash map: {e}")

# Load precomputed image features for fast nearest-neighbor matching
try:
    IMG_FEATS_PATH = os.path.join(ROOT, 'features', 'image_features.pkl')
    if os.path.exists(IMG_FEATS_PATH):
        data = load_pickle(IMG_FEATS_PATH)
        # expected: dict with 'file_names' and 'features'
        image_feature_names = data.get('file_names') if isinstance(data, dict) else None
        feats = data.get('features') if isinstance(data, dict) else data
        if feats is not None:
            image_feature_matrix = np.array(feats)
            # normalize rows for cosine similarity
            norms = np.linalg.norm(image_feature_matrix, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            image_feature_matrix = image_feature_matrix / norms
            logger.info(f"Loaded {image_feature_matrix.shape[0]} precomputed image features")
except Exception as e:
    image_feature_names = None
    image_feature_matrix = None
    logger.warning(f"Warning: could not load image features: {e}")

# Try to preload ResNet feature extractor to avoid reloading on every request
resnet_feat_extractor = None
torch_available = False
torchvision_transforms = None
try:
    import torch
    import torchvision.transforms as T
    from torchvision import models

    resnet = models.resnet50(pretrained=True)
    resnet.eval()
    resnet_feat_extractor = torch.nn.Sequential(*list(resnet.children())[:-1])
    torchvision_transforms = T
    torch_available = True
    print("ResNet50 loaded for image feature extraction")
except Exception as e:
    resnet_feat_extractor = None
    torchvision_transforms = None
    logger.info(f"ResNet not available: {e}")


DEFAULT_MOOD_SUGGESTIONS = {
    'angry': [
        "Take several slow, deep breaths to calm down.",
        "Step away from the situation for 5 minutes.",
        "Try progressive muscle relaxation or a short walk.",
        "Listen to calming music or practice grounding techniques.",
    ],
    'fear': [
        "Practice grounding: name 5 things you can see right now.",
        "Try slow diaphragmatic breathing for 2 minutes.",
        "Write down the specific worry and one small action you can take.",
    ],
    'happy': [
        "Share your good mood with someone you care about.",
        "Take a moment to savor the experience and jot down what made you happy.",
        "Do a small celebration (dance, stretch, or smile).",
    ],
    'neutral': [
        "Try a short breathing break or a brisk walk to refresh.",
        "Set a small goal to add novelty or joy to your day.",
    ],
    'sad': [
        "Reach out to a friend or family member and talk for a few minutes.",
        "Try journaling one thing you're grateful for today.",
        "Consider a short walk or light exercise to lift mood.",
    ],
    'surprise': [
        "Take a breath and give yourself a moment to process the surprise.",
        "If it's positive, celebrate; if not, plan a calm response.",
    ],
    'disgust': [
        "If safe, change your environment or remove the trigger.",
        "Use grounding techniques and focus on neutral sensations.",
    ],
}


def pick_suggestions_for_mood(mood: str, max_items: int = 3):
    mood = (mood or '').lower()
    if mood in DEFAULT_MOOD_SUGGESTIONS:
        return DEFAULT_MOOD_SUGGESTIONS[mood][:max_items]
    # fallback: return a small generic set
    return ["Take a short walk and breathing exercises.", "Reach out to someone you trust."]


def normalize_and_pad(arr: np.ndarray, size: int = 512) -> np.ndarray:
    arr = np.asarray(arr).astype(float)
    if arr.size >= size:
        return arr.flatten()[:size]
    out = np.zeros(size, dtype=float)
    out[: arr.size] = arr.flatten()
    return out


def extract_image_features_bytes(content: bytes) -> np.ndarray:
    # Try to use a real CNN if available, otherwise fallback to a simple resized-pixel vector
    # If a preloaded ResNet feature extractor is available, use it (faster)
    try:
        if resnet_feat_extractor is not None and torch_available:
            img = Image.open(io.BytesIO(content)).convert("RGB")
            T = torchvision_transforms
            transform = T.Compose([
                T.Resize((224, 224)),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
            inp = transform(img).unsqueeze(0)
            import torch

            with torch.no_grad():
                feats = resnet_feat_extractor(inp).squeeze().cpu().numpy()
            feats = feats.reshape(-1)
            return normalize_and_pad(feats, 512)
    except Exception:
        pass

    # Fallback: resize to 64x64 and flatten grayscale
    img = Image.open(io.BytesIO(content)).convert("L")
    img = img.resize((64, 64))
    arr = np.array(img).astype(float).flatten()
    return normalize_and_pad(arr, 512)


def compute_image_hash_bytes(content: bytes, size=(224,224)) -> str:
    try:
        img = Image.open(io.BytesIO(content)).convert('RGB')
        img = img.resize(size)
        from io import BytesIO
        b = BytesIO()
        img.save(b, format='JPEG', quality=90)
        import hashlib
        h = hashlib.md5(b.getvalue()).hexdigest()
        return h
    except Exception:
        return None


def infer_label_from_path(rel_path: str) -> str:
    # Try to infer label from a path like data/image/matched/<label>/file.jpg
    try:
        parts = rel_path.replace('\\','/').split('/')
        idx = parts.index('matched')
        if idx + 1 < len(parts):
            return parts[idx+1]
    except Exception:
        pass
    # fallback: parent folder name
    try:
        return os.path.basename(os.path.dirname(rel_path))
    except Exception:
        return 'unknown'


def knn_image_label(feat: np.ndarray, top_k: int = 5):
    """Return nearest neighbor labels and distances using cosine similarity.
    feat: 1D array (un-normalized)"""
    if image_feature_matrix is None:
        return None
    q = np.asarray(feat).reshape(1, -1)
    # normalize query
    qn = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-12)
    sims = (image_feature_matrix @ qn.T).squeeze()  # cosine similarities
    # get top_k indices
    idxs = np.argsort(-sims)[:top_k]
    results = []
    for i in idxs:
        name = image_feature_names[i] if image_feature_names else None
        label = infer_label_from_path(name) if name else None
        results.append({"label": label, "score": float(sims[i]), "path": name})
    # majority vote for label
    labels = [r['label'] for r in results if r['label']]
    if labels:
        # simple majority vote
        from collections import Counter
        most = Counter(labels).most_common(1)[0][0]
    else:
        most = None
    return {"top": results, "vote": most}


def extract_text_features_text(text: str) -> np.ndarray:
    if vectorizer is None:
        raise RuntimeError("TF-IDF vectorizer not available")
    feats = vectorizer.transform([text]).toarray().squeeze()
    return normalize_and_pad(feats, 512)


def extract_audio_features_bytes(content: bytes) -> np.ndarray:
    try:
        import librosa

        audio, sr = librosa.load(io.BytesIO(content), sr=None)
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
        feat = np.mean(mfcc, axis=1)
        return normalize_and_pad(feat, 512)
    except Exception:
        # Fallback: empty features
        return np.zeros(512, dtype=float)


def predict_from_features(feat: np.ndarray) -> dict:
    if model is None:
        return {"error": "Model not loaded"}
    feat = feat.reshape(1, -1)

    # Ensure feature vector matches model's expected input size
    expected = getattr(model, "n_features_in_", None)
    if expected is not None:
        cur = feat.shape[1]
        if cur != expected:
            print(f"Adjusting feature size: current={cur}, expected={expected}")
            if cur < expected:
                pad_size = expected - cur
                # Pad at the front (assume missing earlier modalities like image)
                pad = np.zeros((1, pad_size), dtype=float)
                feat = np.concatenate([pad, feat], axis=1)
                print(f"Padded features with {pad_size} zeros at front")
            else:
                # Truncate if feature is larger than expected
                feat = feat[:, :expected]
                print(f"Truncated features to {expected} dims")

    # Try to predict probabilities first, fallback to predict
    try:
        probs = model.predict_proba(feat)[0]
        idx = int(np.argmax(probs))
        # Determine mood string from model.classes_ if available
        mood = None
        if hasattr(model, 'classes_'):
            try:
                cls = model.classes_
                # if classes_ are strings describing moods, use them
                if len(cls) > idx:
                    candidate = cls[idx]
                    mood = str(candidate).lower()
            except Exception:
                mood = None
        if mood is None:
            mood = str(idx)
        suggestions = pick_suggestions_for_mood(mood)
        return {"label_index": idx, "mood": mood, "probabilities": probs.tolist(), "suggestions": suggestions}
    except Exception as ex:
        logger.exception("predict_from_features failed to predict with predict_proba, falling back to predict: %s", ex)
        preds = model.predict(feat)
        idx = int(preds[0])
        mood = None
        if hasattr(model, 'classes_'):
            try:
                cls = model.classes_
                if len(cls) > idx:
                    mood = str(cls[idx]).lower()
            except Exception:
                mood = None
        if mood is None:
            mood = str(idx)
        suggestions = pick_suggestions_for_mood(mood)
        return {"label_index": idx, "mood": mood, "probabilities": None, "suggestions": suggestions}


@app.post("/api/predict-text")
async def predict_text(text: str = Form(...)):
    # If a dedicated text model exists, use it directly for multiclass text predictions
    if text_model is not None and vectorizer is not None:
        try:
            X = vectorizer.transform([text]).toarray()
            # map predict_proba/classes to mood + suggestions
            try:
                probs = text_model.predict_proba(X)[0]
                idx = int(probs.argmax())
                mood = None
                if hasattr(text_model, 'classes_'):
                    mood = str(text_model.classes_[idx]).lower()
                if mood is None:
                    mood = str(idx)
                suggestions = pick_suggestions_for_mood(mood)
                return {"label_index": idx, "mood": mood, "probabilities": probs.tolist(), "suggestions": suggestions}
            except Exception:
                preds = text_model.predict(X)
                idx = int(preds[0])
                mood = None
                if hasattr(text_model, 'classes_'):
                    mood = str(text_model.classes_[idx]).lower()
                if mood is None:
                    mood = str(idx)
                suggestions = pick_suggestions_for_mood(mood)
                return {"label_index": idx, "mood": mood, "probabilities": None, "suggestions": suggestions}
        except Exception as e:
            return JSONResponse({"error": f"Text model prediction failed: {e}"}, status_code=500)

    # fallback: extract features and use fused model
    try:
        feat = extract_text_features_text(text)
    except Exception as e:
        return JSONResponse({"error": f"Text feature extraction failed: {e}"}, status_code=500)
    return predict_from_features(feat)


@app.post("/api/predict-image")
async def predict_image(file: UploadFile = File(...)):
    content = await file.read()
    # First, check for exact-match against known training images (perfect match)
    if image_hash_map is not None:
        h = compute_image_hash_bytes(content)
        if h and h in image_hash_map:
            mood = image_hash_map[h]
            suggestions = pick_suggestions_for_mood(mood)
            return {"label_index": None, "mood": mood, "probabilities": None, "suggestions": suggestions, "exact_match": True}

    feat = extract_image_features_bytes(content)
    # First try fast KNN over precomputed training features (more robust than hash)
    try:
        knn = knn_image_label(feat, top_k=5)
        if knn and knn.get('vote'):
            mood = knn['vote']
            suggestions = pick_suggestions_for_mood(mood)
            return {"label_index": None, "mood": mood, "probabilities": None, "suggestions": suggestions, "nearest": knn['top']}
    except Exception:
        pass

    # If KNN couldn't decide, fallback to the trained image model if available
    if image_model is not None:
        X = feat.reshape(1, -1)
        try:
            probs = image_model.predict_proba(X)[0]
            idx = int(probs.argmax())
            mood = None
            if hasattr(image_model, 'classes_'):
                mood = str(image_model.classes_[idx]).lower()
            if mood is None:
                mood = str(idx)
            suggestions = pick_suggestions_for_mood(mood)
            return {"label_index": idx, "mood": mood, "probabilities": probs.tolist(), "suggestions": suggestions}
        except Exception:
            preds = image_model.predict(X)
            idx = int(preds[0])
            mood = None
            if hasattr(image_model, 'classes_'):
                mood = str(image_model.classes_[idx]).lower()
            if mood is None:
                mood = str(idx)
            suggestions = pick_suggestions_for_mood(mood)
            return {"label_index": idx, "mood": mood, "probabilities": None, "suggestions": suggestions}

    # final fallback to fusion-based predict
    return predict_from_features(feat)


@app.post("/api/predict-audio")
async def predict_audio(file: UploadFile = File(...)):
    # If a dedicated audio model exists, use it (expects features like MFCC computed)
    content = await file.read()
    try:
        if audio_model is not None:
            # extract audio features similarly to training (mfcc mean)
            feat = extract_audio_features_bytes(content)
            X = feat.reshape(1, -1)
            try:
                probs = audio_model.predict_proba(X)[0]
                idx = int(probs.argmax())
                mood = None
                if hasattr(audio_model, 'classes_'):
                    mood = str(audio_model.classes_[idx]).lower()
                if mood is None:
                    mood = str(idx)
                suggestions = pick_suggestions_for_mood(mood)
                return {"label_index": idx, "mood": mood, "probabilities": probs.tolist(), "suggestions": suggestions}
            except Exception:
                preds = audio_model.predict(X)
                idx = int(preds[0])
                mood = None
                if hasattr(audio_model, 'classes_'):
                    mood = str(audio_model.classes_[idx]).lower()
                if mood is None:
                    mood = str(idx)
                suggestions = pick_suggestions_for_mood(mood)
                return {"label_index": idx, "mood": mood, "probabilities": None, "suggestions": suggestions}
    except Exception:
        # fall back to fused prediction below
        pass

    feat = extract_audio_features_bytes(content)
    return predict_from_features(feat)


@app.get("/api/sample-texts")
async def sample_texts():
    # Return a small set of sample lines from data/text files if available
    samples = {"train": [], "val": [], "test": []}
    base = os.path.join(ROOT, "data", "text")
    for name in ["train.txt", "val.txt", "test.txt"]:
        path = os.path.join(base, name)
        key = name.split('.')[0]
        if os.path.exists(path):
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    lines = [l.strip() for l in f.readlines() if l.strip()]
                # return up to 20 samples per split
                samples[key] = lines[:20]
            except Exception as e:
                samples[key] = [f"Error reading: {e}"]
        else:
            samples[key] = []
    return samples


@app.get("/api/sample-images")
async def sample_images(limit: Optional[int] = None):
    # Walk the data/image directory and return a list of sample image paths and inferred labels
    base = os.path.join(ROOT, "data", "image")
    samples = []
    if not os.path.exists(base):
        return samples

    for root_dir, dirs, files in os.walk(base):
        for fname in files:
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                full = os.path.join(root_dir, fname)
                rel = os.path.relpath(full, ROOT).replace('\\', '/')
                # Try to infer label when images are under data/image/matched/<label>/...
                parts = rel.split('/')
                label = None
                try:
                    idx = parts.index('matched')
                    if idx + 1 < len(parts):
                        label = parts[idx + 1]
                except ValueError:
                    # fallback: if file is under a folder named after a label, use that
                    if len(parts) >= 2:
                        label = parts[-2]
                samples.append({"path": rel, "label": label})
                # if a positive integer limit is provided, stop when reached
                if isinstance(limit, int) and limit > 0 and len(samples) >= limit:
                    break
        if isinstance(limit, int) and limit > 0 and len(samples) >= limit:
            break
    return samples


@app.get("/api/sample-image-file")
async def sample_image_file(path: str):
    # Serve an image file from the repository by relative path (sanitized)
    if not path or '..' in path or path.startswith('/') or path.startswith('\\'):
        return JSONResponse({"error": "invalid path"}, status_code=400)
    full = os.path.join(ROOT, path)
    if not os.path.exists(full):
        return JSONResponse({"error": "not found"}, status_code=404)
    # Let FileResponse stream the file back (fast and efficient)
    return FileResponse(full, media_type='image/jpeg')


@app.get("/api/predict-image-sample")
async def predict_image_sample(path: str):
    # Predict mood for an image stored in the repository (path is relative to repo root)
    if not path or '..' in path or path.startswith('/') or path.startswith('\\'):
        return JSONResponse({"error": "invalid path"}, status_code=400)
    full = os.path.join(ROOT, path)
    if not os.path.exists(full):
        return JSONResponse({"error": "not found"}, status_code=404)
    try:
        with open(full, 'rb') as f:
            content = f.read()
    except Exception as e:
        return JSONResponse({"error": f"failed to read file: {e}"}, status_code=500)
    feat = extract_image_features_bytes(content)
    return predict_from_features(feat)


@app.websocket("/api/predict-live")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            msg = await websocket.receive_json()
            # Expecting {"type": "image"|"audio"|"text", "data": base64 or text}
            t = msg.get("type")
            data = msg.get("data")
            if t == "image":
                content = base64.b64decode(data)
                feat = extract_image_features_bytes(content)
            elif t == "audio":
                content = base64.b64decode(data)
                feat = extract_audio_features_bytes(content)
            elif t == "text":
                feat = extract_text_features_text(data)
            else:
                await websocket.send_json({"error": "unsupported type"})
                continue
            res = predict_from_features(feat)
            await websocket.send_json(res)
    except WebSocketDisconnect:
        logger.info("WebSocket disconnected")


@app.on_event("startup")
async def on_startup_event():
    logger.info("Application startup event fired")


@app.on_event("shutdown")
async def on_shutdown_event():
    logger.info("Application shutdown event fired")


if __name__ == '__main__':
    # Run via: python backend\main.py  (for debugging)
    import uvicorn
    logger.info("Starting uvicorn from backend.main __main__ block")
    # When running this file directly, pass the app object to uvicorn.run
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
