import os
import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# Train an image multiclass model from existing feature npy files under scripts/features/
FEATS_PATH = os.path.join('scripts', 'features', 'train_image_features.npy')
LABELS_PATH = os.path.join('scripts', 'features', 'train_labels.npy')
MODEL_OUT = os.path.join('models', 'image_model.pkl')

if not os.path.exists(FEATS_PATH) or not os.path.exists(LABELS_PATH):
    raise SystemExit('Expected feature and label npy files under scripts/features/. Run extract_image_features or create those files first.')

X = np.load(FEATS_PATH)
y = np.load(LABELS_PATH)

# If labels are numeric indices, we need class names — try to infer from data/image/matched
unique = None
try:
    # attempt to load label names from data/image/matched folder ordering
    base = os.path.join('data', 'image', 'matched')
    if os.path.exists(base):
        classes = sorted([d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))])
        unique = classes
except Exception:
    unique = None

if unique is None:
    # fallback to numeric label names
    unique = [str(i) for i in sorted(list(set(y.tolist())))]

print('Feature shape', X.shape, 'Labels shape', y.shape)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

clf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42)
clf.fit(X_train, y_train)

print('Eval:')
print(classification_report(y_test, clf.predict(X_test)))

# Attach classes_ mapping. If y is numeric and we had class names, map indices -> names
try:
    # if y contains indices that map to unique list
    if all(isinstance(v, (int, np.integer)) for v in y.tolist()):
        # unique should be ordered names for indices
        if len(unique) >= (max(y) + 1):
            clf.classes_ = np.array(unique)
        else:
            clf.classes_ = np.array([str(i) for i in sorted(list(set(y.tolist())))])
    else:
        clf.classes_ = np.array([str(x) for x in sorted(list(set(y.tolist())))])
except Exception:
    clf.classes_ = np.array([str(i) for i in sorted(list(set(y.tolist())))])

os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)
with open(MODEL_OUT, 'wb') as f:
    pickle.dump(clf, f)

print('Saved image model to', MODEL_OUT)
