import os
import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

FEATURE_DIR = "features"

def load_features(path):
    if not os.path.exists(path):
        print(f"⚠️ Warning: {path} not found.")
        return np.zeros((0, 0))
    with open(path, "rb") as f:
        data = pickle.load(f)
    if isinstance(data, dict):
        if "features" in data:
            data = data["features"]
        else:
            data = list(data.values())
    arr = np.array(data)
    if arr.ndim == 1:
        arr = np.expand_dims(arr, axis=0)
    return arr

def fix_shape(arr):
    if arr is None or arr.size == 0:
        return np.zeros((0, 512))
    if arr.ndim == 1:
        arr = arr.reshape(len(arr), -1)
    return arr

print("🔹 Loading features...")

image_features = fix_shape(load_features(os.path.join(FEATURE_DIR, "image_features.pkl")))
text_features = fix_shape(load_features(os.path.join(FEATURE_DIR, "text_features.pkl")))
audio_features = fix_shape(load_features(os.path.join(FEATURE_DIR, "audio_features.pkl")))

print(f"✅ Loaded: Image {image_features.shape}, Text {text_features.shape}, Audio {audio_features.shape}")

# If audio is empty, skip it
features_to_concat = [f for f in [image_features, text_features, audio_features] if f.size > 0]
if not features_to_concat:
    raise ValueError("❌ No valid feature arrays found!")

# Align dataset sizes
min_len = min(f.shape[0] for f in features_to_concat)
features_to_concat = [f[:min_len] for f in features_to_concat]

# Concatenate
X = np.concatenate(features_to_concat, axis=1)

# Dummy labels (split 50-50)
y = np.array([0]*(min_len//2) + [1]*(min_len - min_len//2))

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
print("🧠 Training RandomForest classifier...")
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

# Evaluate
y_pred = clf.predict(X_test)
print("✅ Classification Report:\n", classification_report(y_test, y_pred))
print("🎉 Fusion model training completed successfully!")

# Save the trained fusion model
os.makedirs("models", exist_ok=True)
MODEL_PATH = os.path.join("models", "fusion_model.pkl")
with open(MODEL_PATH, "wb") as f:
    pickle.dump(clf, f)

print(f"💾 Fusion model saved to {MODEL_PATH}")

# Note: TF-IDF vectorizer is saved by `extract_text_features.py` as `features/tfidf_vectorizer.pkl`.
