import os
import pickle
from tqdm import tqdm
import numpy as np

try:
    import librosa
except Exception:
    raise SystemExit('librosa is required. Install with: pip install librosa soundfile')

# Directories to search for audio files
BASE_DIRS = [os.path.join('data', 'audio'), os.path.join('data', 'audio_speech_actors_01-24')]
OUT_PATH = os.path.join('features', 'audio_features.pkl')

files = []
for base in BASE_DIRS:
    if not os.path.exists(base):
        continue
    for root, dirs, fnames in os.walk(base):
        for f in fnames:
            if f.lower().endswith(('.wav', '.flac', '.mp3', '.m4a')):
                files.append(os.path.join(root, f))

print(f'Found {len(files)} audio files')

feats = []
names = []

for p in tqdm(files):
    try:
        y, sr = librosa.load(p, sr=None, mono=True)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        feat = np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])
        feats.append(feat)
        names.append(os.path.relpath(p))
    except Exception as e:
        print('Skipped', p, e)

feats = np.array(feats)
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
with open(OUT_PATH, 'wb') as f:
    pickle.dump({'file_names': names, 'features': feats}, f)

print(f'Saved {feats.shape[0]} audio feature vectors to {OUT_PATH}')
