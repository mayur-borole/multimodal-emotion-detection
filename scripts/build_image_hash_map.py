import os
import hashlib
from PIL import Image
import pickle

OUT = os.path.join('features', 'image_hash_map.pkl')
BASE = os.path.join('data', 'image', 'matched')

def norm_image_bytes(path, size=(224,224)):
    img = Image.open(path).convert('RGB')
    img = img.resize(size)
    # save to bytes in a canonical format
    from io import BytesIO
    b = BytesIO()
    img.save(b, format='JPEG', quality=90)
    return b.getvalue()

def md5_bytes(b):
    m = hashlib.md5()
    m.update(b)
    return m.hexdigest()

mapping = {}
count = 0
for root, dirs, files in os.walk(BASE):
    for f in files:
        if not f.lower().endswith(('.jpg','.jpeg','.png')):
            continue
        full = os.path.join(root, f)
        rel = os.path.relpath(full)
        # infer label as the folder name under matched
        parts = rel.replace('\\','/').split('/')
        label = None
        try:
            idx = parts.index('matched')
            if idx + 1 < len(parts):
                label = parts[idx+1]
        except ValueError:
            label = os.path.basename(os.path.dirname(full))
        try:
            b = norm_image_bytes(full)
            h = md5_bytes(b)
            mapping[h] = label
            count += 1
        except Exception as e:
            print('skip', full, e)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, 'wb') as f:
    pickle.dump(mapping, f)

print('Saved', count, 'hash entries to', OUT)
