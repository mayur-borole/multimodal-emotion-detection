import os
import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# Train audio multiclass classifier if audio files are organized under data/audio/matched/<label>/*
# Otherwise, this script will attempt to use a mapping or abort.

AUDIO_BASE = os.path.join('data', 'audio')
FEATURES_IN = os.path.join('features', 'audio_features.pkl')
MODEL_OUT = os.path.join('models', 'audio_model.pkl')

# If there is a 'matched' subdir structure like data/audio/matched/<label>/*, use that.
matched_dir = os.path.join('data', 'audio', 'matched')

# Helper: detect RAVDESS-like filenames under audio_speech_actors_01-24 and map emotion code to labels
RAVDESS_BASE = os.path.join('data', 'audio', 'audio_speech_actors_01-24')
EMO_MAP = {
    '01': 'neutral',
    '02': 'calm',
    '03': 'happy',
    '04': 'sadness',
    '05': 'anger',
    '06': 'fear',
    '07': 'disgust',
    '08': 'surprise'
}

if os.path.exists(matched_dir):
    # Original folder-labeled case
    print('Training from folder labels under', matched_dir)
    paths = []
    labels = []
    for label_dir in sorted(os.listdir(matched_dir)):
        full_dir = os.path.join(matched_dir, label_dir)
        if not os.path.isdir(full_dir):
            continue
        for fname in os.listdir(full_dir):
            if fname.lower().endswith(('.wav', '.flac', '.mp3')):
                paths.append(os.path.join(full_dir, fname))
                labels.append(label_dir)
    if len(paths) == 0:
        print('No labeled audio files found under matched/. Aborting.')
        raise SystemExit(1)
    # Compute features on the fly
    try:
        import librosa
    except Exception:
        raise SystemExit('librosa is required. Install it first.')
    feats = []
    labs = []
    for p, lab in zip(paths, labels):
        try:
            y, sr = librosa.load(p, sr=None, mono=True)
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
            feat = np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])
            feats.append(feat)
            labs.append(lab)
        except Exception as e:
            print('Skipping', p, e)
    X = np.array(feats)
    unique = sorted(list(set(labs)))
    y = np.array([unique.index(l) for l in labs])
    print('Feature shape', X.shape)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    clf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42)
    clf.fit(X_train, y_train)
    print('Eval:')
    print(classification_report(y_test, clf.predict(X_test), target_names=unique))
    clf.classes_ = np.array(unique)
    os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)
    with open(MODEL_OUT, 'wb') as f:
        pickle.dump(clf, f)
    print('Saved audio model to', MODEL_OUT)
elif os.path.exists(RAVDESS_BASE):
    # Use RAVDESS-style filenames to create labels from audio_speech_actors dataset
    print('Detected RAVDESS-style dataset under', RAVDESS_BASE)
    # Ensure features file exists
    if not os.path.exists(FEATURES_IN):
        raise SystemExit('Expected features file at ' + FEATURES_IN + ' — run extract_audio_features first.')
    with open(FEATURES_IN, 'rb') as f:
        data = pickle.load(f)
    file_names = data.get('file_names') if isinstance(data, dict) else None
    feats = data.get('features') if isinstance(data, dict) else data
    if file_names is None or feats is None:
        raise SystemExit('Unexpected features file format')
    X = np.array(feats)
    labs = []
    for rel in file_names:
        base = os.path.basename(rel)
        parts = base.split('-')
        if len(parts) >= 3:
            emo_code = parts[2]
            lab = EMO_MAP.get(emo_code, 'unknown')
        else:
            lab = 'unknown'
        labs.append(lab)
    # filter out unknown labels
    valid_idxs = [i for i,l in enumerate(labs) if l != 'unknown']
    if len(valid_idxs) == 0:
        raise SystemExit('No recognizable RAVDESS-coded files found')
    X = X[valid_idxs]
    labs = [labs[i] for i in valid_idxs]
    unique = sorted(list(set(labs)))
    y = np.array([unique.index(l) for l in labs])
    print('Feature shape', X.shape, 'Labels:', unique)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    clf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42)
    clf.fit(X_train, y_train)
    print('Eval:')
    print(classification_report(y_test, clf.predict(X_test), target_names=unique))
    clf.classes_ = np.array(unique)
    os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)
    with open(MODEL_OUT, 'wb') as f:
        pickle.dump(clf, f)
    print('Saved audio model to', MODEL_OUT)
else:
    print('No labeled audio folder structure found (data/audio/matched/<label>), and no RAVDESS-like dataset found.')
    print('If you have labels, place audio under data/audio/matched/<label>/* and rerun, or ensure RAVDESS files are in data/audio/audio_speech_actors_01-24')
    if os.path.exists(FEATURES_IN):
        print('However, features file exists at', FEATURES_IN, 'you could train a model from that if you have labels mapping.')
    raise SystemExit(1)
