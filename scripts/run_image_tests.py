import os
import requests
import json

BASE = 'http://127.0.0.1:8000'
DATA_DIR = os.path.join('data', 'image', 'matched')
labels = ['angry','fear','happy','neutral','sad','surprise','disgust']

samples = []
for lab in labels:
    d = os.path.join(DATA_DIR, lab)
    if not os.path.isdir(d):
        continue
    # pick first image file
    for f in os.listdir(d):
        if f.lower().endswith(('.jpg','.jpeg','.png')):
            samples.append((lab, os.path.join(d, f)))
            break

if not samples:
    print('No sample images found under', DATA_DIR)
    raise SystemExit(1)

print('Testing', len(samples), 'labels')
for lab, path in samples:
    print('---')
    print('file:', path)
    try:
        with open(path, 'rb') as fh:
            r = requests.post(BASE + '/api/predict-image', files={'file': ('img.jpg', fh, 'image/jpeg')}, timeout=30)
        print('status', r.status_code)
        try:
            j = r.json()
            print(json.dumps(j, indent=2))
        except Exception:
            print('non-json response:', r.text[:400])
    except Exception as e:
        print('error posting', e)

print('\nDone')
