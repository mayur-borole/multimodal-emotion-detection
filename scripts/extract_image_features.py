import os
import pickle
from PIL import Image
from tqdm import tqdm
import torch
import torch.nn as nn
from torchvision import models, transforms

# =============================================
# 📁 PATH SETTINGS
# =============================================
IMAGE_DIR = "data/image/matched"
OUTPUT_PATH = "features/image_features.pkl"

# =============================================
# 🧩 IMAGE TRANSFORM
# =============================================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# =============================================
# 🧠 LOAD RESNET18 MODEL
# =============================================
print("🔹 Loading ResNet18 model...")
from torchvision.models import resnet18, ResNet18_Weights
model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
model = nn.Sequential(*list(model.children())[:-1])  # Remove classification head
model.eval()

# =============================================
# 🖼️ COLLECT ALL IMAGE PATHS
# =============================================
image_paths = []
for root, _, files in os.walk(IMAGE_DIR):
    for file in files:
        if file.lower().endswith(('.jpg', '.jpeg', '.png')):
            image_paths.append(os.path.join(root, file))

print(f"🔹 Extracting features from {len(image_paths)} images...")

# =============================================
# 🔍 FEATURE EXTRACTION
# =============================================
features = []
file_names = []

for path in tqdm(image_paths):
    try:
        img = Image.open(path).convert("RGB")
        img_tensor = transform(img).unsqueeze(0)

        with torch.no_grad():
            feat = model(img_tensor).squeeze().numpy()

        features.append(feat)
        file_names.append(os.path.basename(path))
    except Exception as e:
        print(f"⚠️ Skipped {path}: {e}")

# =============================================
# 💾 SAVE FEATURES
# =============================================
features_dict = {
    "file_names": file_names,
    "features": features
}

os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
with open(OUTPUT_PATH, "wb") as f:
    pickle.dump(features_dict, f)

print(f"✅ Extracted features for {len(features)} images.")
print(f"🎉 Image features saved to {OUTPUT_PATH}")
