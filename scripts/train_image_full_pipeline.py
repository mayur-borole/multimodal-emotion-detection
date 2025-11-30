import os
from PIL import Image
from tqdm import tqdm
import numpy as np
import pickle

def extract_features_from_dirs(dirs, transform, model, device='cpu'):
    paths = []
    labels = []
    for base_dir, label in dirs:
        if not os.path.exists(base_dir):
            continue
        for root, _, files in os.walk(base_dir):
            for f in files:
                if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                    paths.append(os.path.join(root, f))
                    labels.append(label)
    feats = []
    for p in tqdm(paths, desc='Extracting features'):
        try:
            img = Image.open(p).convert('RGB')
            x = transform(img).unsqueeze(0).to(device)
            with torch.no_grad():
                out = model(x).squeeze().cpu().numpy()
            feats.append(out.flatten())
        except Exception as e:
            print('skip', p, e)
    return np.array(feats), np.array(labels), paths


if __name__ == '__main__':
    import torch
    import torch.nn as nn
    from torchvision import transforms
    from torchvision.models import resnet18, ResNet18_Weights
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report

    # Directories
    TRAIN_DIRS = []
    BASE = os.path.join('data', 'image')
    # include data/image/train and data/image/matched (if present)
    for sub in ['train', 'matched']:
        d = os.path.join(BASE, sub)
        if os.path.exists(d):
            for lbl in os.listdir(d):
                p = os.path.join(d, lbl)
                if os.path.isdir(p):
                    TRAIN_DIRS.append((p, lbl))

    TEST_DIRS = []
    dtest = os.path.join(BASE, 'test')
    if os.path.exists(dtest):
        for lbl in os.listdir(dtest):
            p = os.path.join(dtest, lbl)
            if os.path.isdir(p):
                TEST_DIRS.append((p, lbl))

    print('Train label dirs count:', len(TRAIN_DIRS), 'Test label dirs count:', len(TEST_DIRS))

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Using device', device)
    weights = ResNet18_Weights.IMAGENET1K_V1
    rn = resnet18(weights=weights)
    rn = nn.Sequential(*list(rn.children())[:-1])
    rn.eval()
    rn.to(device)

    # Extract train features
    if len(TRAIN_DIRS) == 0:
        raise SystemExit('No train dirs found under data/image/(train|matched)')
    X_train_feats, y_train_labels, train_paths = extract_features_from_dirs(TRAIN_DIRS, transform, rn, device)
    print('Train features shape', X_train_feats.shape)

    # Extract test features
    if len(TEST_DIRS) == 0:
        print('No test dirs found under data/image/test - using 20% split from training')
        X = X_train_feats
        y = y_train_labels
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    else:
        X_test_feats, y_test_labels, test_paths = extract_features_from_dirs(TEST_DIRS, transform, rn, device)
        print('Test features shape', X_test_feats.shape)

    # Prepare numeric labels
    unique_labels = sorted(list(set(list(y_train_labels) + (list(y_test_labels) if len(TEST_DIRS)>0 else []))))
    label_to_idx = {l:i for i,l in enumerate(unique_labels)}
    y_train_idx = np.array([label_to_idx[l] for l in y_train_labels])
    if len(TEST_DIRS) > 0:
        y_test_idx = np.array([label_to_idx[l] for l in y_test_labels])

    # Train model
    print('Training RandomForest on', len(unique_labels), 'classes')
    clf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42)
    if len(TEST_DIRS) > 0:
        clf.fit(X_train_feats, y_train_idx)
        y_pred = clf.predict(X_test_feats)
        print('Eval on test dir:')
        print(classification_report(y_test_idx, y_pred, target_names=unique_labels, zero_division=0))
    else:
        clf.fit(Xtr, ytr)
        y_pred = clf.predict(Xte)
        print('Eval (split):')
        print(classification_report(yte, y_pred, target_names=unique_labels, zero_division=0))

    # attach classes_ mapping
    clf.classes_ = np.array(unique_labels)
    os.makedirs('models', exist_ok=True)
    with open(os.path.join('models', 'image_model.pkl'), 'wb') as f:
        pickle.dump(clf, f)
    print('Saved image model to models/image_model.pkl')
