import os
import pickle
import numpy as np

def normalize_and_pad(arr: np.ndarray, size: int = 512) -> np.ndarray:
    arr = np.asarray(arr).astype(float)
    if arr.size >= size:
        return arr.flatten()[:size]
    out = np.zeros(size, dtype=float)
    out[: arr.size] = arr.flatten()
    return out

ROOT = os.getcwd()
VECT_PATH = os.path.join(ROOT, 'features', 'tfidf_vectorizer.pkl')
MODEL_PATH = os.path.join(ROOT, 'models', 'fusion_model.pkl')

text = "how dare you to do this"

if not os.path.exists(VECT_PATH):
    print('Vectorizer not found at', VECT_PATH)
    raise SystemExit(1)
if not os.path.exists(MODEL_PATH):
    print('Model not found at', MODEL_PATH)
    raise SystemExit(1)

with open(VECT_PATH, 'rb') as f:
    vectorizer = pickle.load(f)
with open(MODEL_PATH, 'rb') as f:
    model = pickle.load(f)

# Extract TF-IDF features
feats = vectorizer.transform([text]).toarray().squeeze()
feats = normalize_and_pad(feats, 512).reshape(1, -1)
# Adjust to model expected size if available
expected = getattr(model, 'n_features_in_', None)
if expected is not None:
    cur = feats.shape[1]
    if cur < expected:
        pad_size = expected - cur
        pad = np.zeros((1, pad_size), dtype=float)
        feats = np.concatenate([pad, feats], axis=1)
    elif cur > expected:
        feats = feats[:, :expected]

print('feature shape', feats.shape)
try:
    probs = model.predict_proba(feats)[0]
    label = int(np.argmax(probs))
    print('label', label)
    print('probabilities', probs.tolist())
except Exception as e:
    print('predict_proba failed, trying predict:', e)
    pred = model.predict(feats)
    print('pred', int(pred[0]))

