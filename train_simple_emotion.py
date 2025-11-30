"""
Simple Live Emotion Detection using Traditional ML
Uses scikit-learn Random Forest instead of deep learning
No TensorFlow required - lighter and faster setup
"""

import os
import cv2
import numpy as np
from PIL import Image
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from tqdm import tqdm

# Configuration
EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprised']
IMG_SIZE = 48
MODEL_PATH = 'models/live_emotion_model_rf.pkl'


def extract_hog_features(image):
    """Extract HOG (Histogram of Oriented Gradients) features from image"""
    # Resize to standard size
    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
    
    # Convert to grayscale if needed
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Compute HOG features
    win_size = (IMG_SIZE, IMG_SIZE)
    block_size = (16, 16)
    block_stride = (8, 8)
    cell_size = (8, 8)
    nbins = 9
    
    hog = cv2.HOGDescriptor(win_size, block_size, block_stride, cell_size, nbins)
    features = hog.compute(image)
    
    return features.flatten()


def load_images_from_folders(base_dirs, use_hog=True):
    """
    Load images and extract features
    """
    features_list = []
    labels = []
    emotion_to_idx = {emotion: idx for idx, emotion in enumerate(EMOTIONS)}
    
    print("Loading images and extracting features...")
    
    total_images = 0
    for base_dir in base_dirs:
        if not os.path.exists(base_dir):
            print(f"Warning: Directory {base_dir} does not exist, skipping...")
            continue
        
        for emotion in EMOTIONS:
            emotion_dir = os.path.join(base_dir, emotion)
            
            if not os.path.exists(emotion_dir):
                # Try alternative spellings
                if emotion == 'surprised':
                    alt_dirs = ['surprise']
                elif emotion == 'surprise':
                    alt_dirs = ['surprised']
                else:
                    alt_dirs = []
                
                found = False
                for alt in alt_dirs:
                    alt_dir = os.path.join(base_dir, alt)
                    if os.path.exists(alt_dir):
                        emotion_dir = alt_dir
                        found = True
                        break
                
                if not found:
                    print(f"Warning: {emotion_dir} not found, skipping...")
                    continue
            
            files = []
            for root, _, filenames in os.walk(emotion_dir):
                for filename in filenames:
                    if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                        files.append(os.path.join(root, filename))
            
            print(f"Processing {emotion}: {len(files)} images")
            
            for img_path in tqdm(files, desc=f"  {emotion}", leave=False):
                try:
                    img = cv2.imread(img_path)
                    if img is None:
                        continue
                    
                    if use_hog:
                        features = extract_hog_features(img)
                    else:
                        # Simple flattened pixel features
                        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                        img_resized = cv2.resize(img_gray, (IMG_SIZE, IMG_SIZE))
                        features = img_resized.flatten() / 255.0
                    
                    features_list.append(features)
                    labels.append(emotion_to_idx[emotion])
                    total_images += 1
                    
                except Exception as e:
                    print(f"Error loading {img_path}: {e}")
    
    print(f"\nTotal images loaded: {total_images}")
    
    if total_images == 0:
        return None, None
    
    X = np.array(features_list)
    y = np.array(labels)
    
    print(f"Feature shape: {X.shape}")
    
    return X, y


def train_model():
    """Main training function"""
    
    print("="*60)
    print("SIMPLE EMOTION RECOGNITION MODEL TRAINING")
    print("Using Random Forest (No TensorFlow required)")
    print("="*60)
    
    # Define data directories
    train_dirs = [
        os.path.join('data', 'image', 'train'),
        os.path.join('data', 'image', 'matched')
    ]
    
    test_dir = os.path.join('data', 'image', 'test')
    
    # Load training data
    print("\n[1/4] Loading training data and extracting features...")
    X_train, y_train = load_images_from_folders(train_dirs, use_hog=True)
    
    if X_train is None or len(X_train) == 0:
        print("Error: No training data found!")
        print(f"Please ensure images are in: {train_dirs}")
        return
    
    # Load or split test data
    if os.path.exists(test_dir):
        print("\n[2/4] Loading test data...")
        X_test, y_test = load_images_from_folders([test_dir], use_hog=True)
        if X_test is None or len(X_test) == 0:
            print("No test data found, using 20% split from training...")
            X_train, X_test, y_train, y_test = train_test_split(
                X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
            )
    else:
        print("\n[2/4] No test directory found, using 20% split from training...")
        X_train, X_test, y_train, y_test = train_test_split(
            X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
        )
    
    print(f"\nDataset split:")
    print(f"  Training samples: {len(X_train)}")
    print(f"  Test samples: {len(X_test)}")
    
    # Train Random Forest model
    print("\n[3/4] Training Random Forest model...")
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=30,
        min_samples_split=5,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=42,
        verbose=1
    )
    
    model.fit(X_train, y_train)
    print("Training complete!")
    
    # Evaluate
    print("\n[4/4] Evaluating model...")
    
    # Training accuracy
    y_train_pred = model.predict(X_train)
    train_acc = accuracy_score(y_train, y_train_pred)
    print(f"Training Accuracy: {train_acc*100:.2f}%")
    
    # Test accuracy
    y_test_pred = model.predict(X_test)
    test_acc = accuracy_score(y_test, y_test_pred)
    print(f"Test Accuracy: {test_acc*100:.2f}%")
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_test_pred, target_names=EMOTIONS))
    
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_test_pred)
    print(cm)
    
    # Save model
    os.makedirs('models', exist_ok=True)
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model, f)
    
    print(f"\n✓ Model saved to {MODEL_PATH}")
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    print(f"You can now run 'python live_simple.py' for live emotion detection")
    

if __name__ == "__main__":
    train_model()
