import os
import pickle
from PIL import Image
from tqdm import tqdm
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# This script trains a multiclass image-only classifier using the dataset under data/image/matched/<label>/*
# It extracts ResNet50 features on the fly and trains a RandomForestClassifier.

IMAGE_BASE = os.path.join('data', 'image', 'matched')
MODEL_OUT = os.path.join('models', 'fusion_model.pkl')

# choose device if torch available
try:
    import torch
    import torch.nn as nn
    from torchvision import transforms, models
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
except Exception as e:
    print('Torch is required to run this script. Please install torch and torchvision.')
    raise

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

print('Loading ResNet50 model for feature extraction...')
resnet = models.resnet50(pretrained=True)
resnet = nn.Sequential(*list(resnet.children())[:-1])
resnet.eval()
resnet.to(device)

paths = []
labels = []

for label_dir in sorted(os.listdir(IMAGE_BASE)):
    full_dir = os.path.join(IMAGE_BASE, label_dir)
    if not os.path.isdir(full_dir):
        continue
    for fname in os.listdir(full_dir):
        if fname.lower().endswith(('.jpg','.jpeg','.png')):
            paths.append(os.path.join(full_dir, fname))
            labels.append(label_dir)

print(f'Found {len(paths)} images across {len(set(labels))} labels')

# extract features
feats = []
new_labels = []
for p, lab in tqdm(list(zip(paths, labels))):
    try:
        img = Image.open(p).convert('RGB')
        inp = transform(img).unsqueeze(0).to(device)
        with torch.no_grad():
            f = resnet(inp).squeeze().cpu().numpy()
        feats.append(f.flatten())
        new_labels.append(lab)
    except Exception as e:
        print('Skipping', p, e)

X = np.array(feats)
# map labels to ints
unique_labels = sorted(list(set(new_labels)))
label_to_idx = {l:i for i,l in enumerate(unique_labels)}
y = np.array([label_to_idx[l] for l in new_labels])

print('Feature shape', X.shape)

# train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print('Training RandomForest classifier...')
clf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42)
clf.fit(X_train, y_train)

print('Evaluating...')
y_pred = clf.predict(X_test)
print(classification_report(y_test, y_pred, target_names=unique_labels))

# attach class names so backend can map
clf.classes_ = np.array(unique_labels)

os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)
with open(MODEL_OUT, 'wb') as f:
    pickle.dump(clf, f)

print('Saved multiclass model to', MODEL_OUT)
print('Label mapping:')
for i,l in enumerate(unique_labels):
    print(i, l)
