import os
import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.feature_extraction.text import TfidfVectorizer

# This script expects data/text/{train.txt,val.txt,test.txt} where each line is "text;label"
# It will train a multiclass text classifier and save the model to models/text_model.pkl

TEXT_DIR = os.path.join('data', 'text')
OUT_MODEL = os.path.join('models', 'text_model.pkl')
VECT_OUT = os.path.join('features', 'tfidf_vectorizer.pkl')

texts = []
labels = []
for fname in ['train.txt', 'val.txt', 'test.txt']:
    p = os.path.join(TEXT_DIR, fname)
    if not os.path.exists(p):
        continue
    with open(p, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line: 
                continue
            if ';' in line:
                t, lab = line.rsplit(';', 1)
                texts.append(t.strip())
                labels.append(lab.strip().lower())
            else:
                # if no label, skip
                continue

print(f'Loaded {len(texts)} text samples and {len(set(labels))} labels')
if len(texts) == 0:
    raise SystemExit('No text samples found')

# TF-IDF
vectorizer = TfidfVectorizer(max_features=512, stop_words='english')
X = vectorizer.fit_transform(texts).toarray()

# map labels to ints
unique = sorted(list(set(labels)))
label_to_idx = {l:i for i,l in enumerate(unique)}
y = np.array([label_to_idx[l] for l in labels])

print('Feature shape', X.shape)

# train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

clf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42)
clf.fit(X_train, y_train)

print('Evaluation:')
print(classification_report(y_test, clf.predict(X_test), target_names=unique))

# attach classes_ as names
clf.classes_ = np.array(unique)

os.makedirs(os.path.dirname(OUT_MODEL), exist_ok=True)
with open(OUT_MODEL, 'wb') as f:
    pickle.dump(clf, f)
print('Saved text model to', OUT_MODEL)

os.makedirs(os.path.dirname(VECT_OUT), exist_ok=True)
with open(VECT_OUT, 'wb') as f:
    pickle.dump(vectorizer, f)
print('Saved TF-IDF vectorizer to', VECT_OUT)
