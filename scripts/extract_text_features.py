import os
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer

# Paths
TEXT_DIR = "data/text"
OUTPUT_PATH = "features/text_features.pkl"

# 1️⃣ Load text data
print("🔹 Loading text data...")
texts = []

for file in ["train.txt", "val.txt", "test.txt"]:
    path = os.path.join(TEXT_DIR, file)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f.readlines() if line.strip()]
            texts.extend(lines)

print(f"✅ Loaded {len(texts)} text samples")

# 2️⃣ Extract TF-IDF features
print("🔹 Extracting TF-IDF features...")
vectorizer = TfidfVectorizer(max_features=512, stop_words="english")
features = vectorizer.fit_transform(texts).toarray()

print(f"✅ Text feature shape: {features.shape}")

# 3️⃣ Ensure features folder exists
os.makedirs("features", exist_ok=True)

# 4️⃣ Save features
with open(OUTPUT_PATH, "wb") as f:
    pickle.dump(features, f)

print(f"🎉 Text features saved to {OUTPUT_PATH}")
 
# 5️⃣ Save the TF-IDF vectorizer for later use by the backend
VECT_PATH = "features/tfidf_vectorizer.pkl"
with open(VECT_PATH, "wb") as f:
    pickle.dump(vectorizer, f)

print(f"🎉 TF-IDF vectorizer saved to {VECT_PATH}")
