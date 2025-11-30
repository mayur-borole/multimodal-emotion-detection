import os
import pickle
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import csv


MODEL_PATH = os.path.join('models', 'image_model.pkl')
TEST_FEATS = os.path.join('scripts', 'features', 'test_image_features.npy')
TEST_LABELS = os.path.join('scripts', 'features', 'test_labels.npy')
IMAGE_FEATS_PKL = os.path.join('features', 'image_features.pkl')
OUT_DIR = os.path.join('features', 'eval_image')
os.makedirs(OUT_DIR, exist_ok=True)

print('Loading model:', MODEL_PATH)
model = pickle.load(open(MODEL_PATH, 'rb'))
classes = getattr(model, 'classes_', None)
print('model.classes_ len:', len(classes) if classes is not None else 0)
print('model.classes_:', classes)

print('Loading test labels:', TEST_LABELS)
y = np.load(TEST_LABELS)
print('test labels dtype:', y.dtype)
print('unique labels (sample):', np.unique(y)[:50])

print('Loading test features:', TEST_FEATS)
X = np.load(TEST_FEATS)
print('X shape', X.shape)

# run predictions
print('Predicting...')
pred = model.predict(X)
print('pred sample:', pred[:10])
print('pred dtype:', pred.dtype)

# Map numeric predictions to class names if possible
def to_label_array(arr):
    # if model has classes_ and arr is numeric indices, map; otherwise stringify
    if classes is not None:
        try:
            # if arr is integer indices
            if np.issubdtype(arr.dtype, np.integer):
                return np.array([str(classes[int(v)]) for v in arr])
        except Exception:
            pass
    # fallback: cast to string
    return arr.astype(str)

true_names = to_label_array(y)
pred_names = to_label_array(pred)

# If true_names are numeric strings (e.g. '0','1',...) try to map them to folder names under data/image/matched
if all(isinstance(x, str) and x.isdigit() for x in true_names):
    try:
        folder_base = os.path.join('data', 'image', 'matched')
        folder_labels = sorted([d for d in os.listdir(folder_base) if os.path.isdir(os.path.join(folder_base, d))])
        max_idx = max([int(x) for x in true_names])
        if len(folder_labels) > max_idx:
            print('Mapping numeric test labels to folder names from data/image/matched')
            true_names = np.array([folder_labels[int(x)] for x in true_names])
        else:
            print('Folder labels length', len(folder_labels), 'not sufficient to map numeric labels')
    except Exception as e:
        print('Could not map numeric labels to folder names:', e)

print('Computing classification report...')
# Let sklearn infer labels from present true/pred values to avoid mismatches
report = classification_report(true_names, pred_names, zero_division=0)
print(report)
with open(os.path.join(OUT_DIR, 'classification_report.txt'), 'w', encoding='utf-8') as f:
    f.write(report)

cm = confusion_matrix(true_names, pred_names)
print('Confusion matrix shape:', cm.shape)
np.save(os.path.join(OUT_DIR, 'confusion_matrix.npy'), cm)

# Save misclassified examples to CSV
mis_csv = os.path.join(OUT_DIR, 'misclassified.csv')
with open(mis_csv, 'w', newline='', encoding='utf-8') as csvf:
    writer = csv.writer(csvf)
    writer.writerow(['index', 'true', 'pred'])
    for i, (t, p) in enumerate(zip(true_names, pred_names)):
        if t != p:
            writer.writerow([i, t, p])

print('Saved classification report and misclassified list to', OUT_DIR)

# Attempt to attach filenames for misclassified samples if full image features with names exist
if os.path.exists(IMAGE_FEATS_PKL):
    try:
        print('Loading full image features to map filenames...')
        full = pickle.load(open(IMAGE_FEATS_PKL, 'rb'))
        file_names = full.get('file_names') if isinstance(full, dict) else None
        feats_all = np.array(full.get('features')) if isinstance(full, dict) else None
        if file_names is not None and feats_all is not None:
            # normalize for cosine similarity
            def normalize_rows(a):
                n = np.linalg.norm(a, axis=1, keepdims=True)
                n[n == 0] = 1.0
                return a / n
            feats_all_n = normalize_rows(feats_all.reshape(len(feats_all), -1))
            X_n = normalize_rows(X.reshape(len(X), -1))
            # compute similarities in batches if needed
            sims = X_n @ feats_all_n.T
            best_idx = np.argmax(sims, axis=1)
            # write a richer CSV with filenames for misclassified
            mis_with_files = os.path.join(OUT_DIR, 'misclassified_with_files.csv')
            with open(mis_with_files, 'w', newline='', encoding='utf-8') as cf:
                w = csv.writer(cf)
                w.writerow(['index', 'true', 'pred', 'matched_file', 'score'])
                for i, (t, p) in enumerate(zip(true_names, pred_names)):
                    if t != p:
                        fi = file_names[int(best_idx[i])]
                        score = float(sims[i, int(best_idx[i])])
                        w.writerow([i, t, p, fi, score])
            print('Saved misclassified_with_files to', mis_with_files)
    except Exception as e:
        print('Failed to map filenames:', e)

print('Done')
