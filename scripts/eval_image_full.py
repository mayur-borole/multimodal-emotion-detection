import os
import pickle
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

MODEL_PATH = os.path.join('models', 'image_model.pkl')
TEST_FEATS = os.path.join('scripts', 'features', 'test_image_features.npy')
TEST_LABELS = os.path.join('scripts', 'features', 'test_labels.npy')
OUT_REPORT = os.path.join('features', 'image_eval_report.txt')
OUT_CONF = os.path.join('features', 'image_confusion.npy')
OUT_MIS = os.path.join('features', 'image_misclassified.npy')

if not os.path.exists(MODEL_PATH):
    raise SystemExit('Image model not found at ' + MODEL_PATH)
if not os.path.exists(TEST_FEATS) or not os.path.exists(TEST_LABELS):
    raise SystemExit('Test features/labels not found under scripts/features. Run extract scripts first.')

print('Loading model...')
with open(MODEL_PATH, 'rb') as f:
    model = pickle.load(f)

print('Loading test features...')
X = np.load(TEST_FEATS)
y = np.load(TEST_LABELS)

print('Shapes:', X.shape, y.shape)

# predict
print('Predicting...')
try:
    y_pred = model.predict(X)
except Exception as e:
    # try padding/truncating like backend
    exp = getattr(model, 'n_features_in_', None)
    if exp is not None:
        cur = X.shape[1]
        if cur < exp:
            pad = np.zeros((X.shape[0], exp - cur), dtype=float)
            Xp = np.concatenate([pad, X], axis=1)
        else:
            Xp = X[:, :exp]
        y_pred = model.predict(Xp)
    else:
        raise

# map class names if available
target_names = None
if hasattr(model, 'classes_'):
    target_names = [str(c) for c in model.classes_]

report = classification_report(y, y_pred, target_names=target_names, output_dict=False)
cm = confusion_matrix(y, y_pred)

print('Saving report to', OUT_REPORT)
with open(OUT_REPORT, 'w', encoding='utf-8') as f:
    f.write('Classification Report\n')
    f.write('=====================\n')
    f.write(report)
    f.write('\n\nConfusion matrix:\n')
    np.savetxt(f, cm, fmt='%d')

np.save(OUT_CONF, cm)

# save misclassified indices and predictions
mis_idx = np.where(y != y_pred)[0]
mis_info = np.vstack([mis_idx, y[mis_idx], y_pred[mis_idx]]).T
np.save(OUT_MIS, mis_info)

print('Evaluation complete. Misclassified count:', len(mis_idx))
print('Report written to', OUT_REPORT)
print('Confusion matrix saved to', OUT_CONF)
print('Misclassified entries saved to', OUT_MIS)
