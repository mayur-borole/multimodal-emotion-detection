"""
Train Deep Learning Model for Emotion Recognition
Creates and trains a CNN model for facial emotion classification
"""

import os
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt

# Configuration
EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
IMG_SIZE = 48  # Standard size for emotion detection
BATCH_SIZE = 32
EPOCHS = 50
# Save model in parent directory's models folder
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'live_emotion_model.h5')


def create_emotion_model(input_shape=(48, 48, 1), num_classes=7):
    """
    Create a CNN model for emotion recognition
    Architecture inspired by mini-Xception
    """
    model = models.Sequential([
        # Block 1
        layers.Conv2D(32, (3, 3), padding='same', input_shape=input_shape),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(32, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Block 2
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Block 3
        layers.Conv2D(128, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(128, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Block 4
        layers.Conv2D(256, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(256, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Fully connected layers
        layers.Flatten(),
        layers.Dense(512),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Dropout(0.5),
        
        layers.Dense(256),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Dropout(0.5),
        
        # Output layer
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model


def load_images_from_folders(base_dirs, img_size=48):
    """
    Load images from folder structure: base_dir/emotion/image.jpg
    """
    images = []
    labels = []
    emotion_to_idx = {emotion: idx for idx, emotion in enumerate(EMOTIONS)}
    
    print("Loading images from directories...")
    
    for base_dir in base_dirs:
        if not os.path.exists(base_dir):
            print(f"Warning: Directory {base_dir} does not exist, skipping...")
            continue
            
        print(f"Processing: {base_dir}")
        
        for emotion in EMOTIONS:
            emotion_dir = os.path.join(base_dir, emotion)
            
            if not os.path.exists(emotion_dir):
                print(f"Warning: {emotion_dir} not found, skipping...")
                continue
            
            file_count = 0
            for root, _, files in os.walk(emotion_dir):
                for filename in files:
                    if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                        try:
                            img_path = os.path.join(root, filename)
                            img = Image.open(img_path).convert('L')  # Convert to grayscale
                            img = img.resize((img_size, img_size))
                            img_array = np.array(img)
                            
                            images.append(img_array)
                            labels.append(emotion_to_idx[emotion])
                            file_count += 1
                            
                        except Exception as e:
                            print(f"Error loading {filename}: {e}")
            
            print(f"  {emotion}: {file_count} images")
    
    images = np.array(images)
    labels = np.array(labels)
    
    # Normalize pixel values to [0, 1]
    images = images.astype('float32') / 255.0
    
    # Add channel dimension for grayscale
    images = np.expand_dims(images, axis=-1)
    
    print(f"\nTotal images loaded: {len(images)}")
    print(f"Image shape: {images.shape}")
    
    return images, labels


def plot_training_history(history, save_path='training_history.png'):
    """Plot training and validation accuracy/loss"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Accuracy plot
    ax1.plot(history.history['accuracy'], label='Train Accuracy')
    ax1.plot(history.history['val_accuracy'], label='Val Accuracy')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True)
    
    # Loss plot
    ax2.plot(history.history['loss'], label='Train Loss')
    ax2.plot(history.history['val_loss'], label='Val Loss')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Training history plot saved to {save_path}")
    plt.close()


def train_model():
    """Main training function"""
    
    print("="*60)
    print("EMOTION RECOGNITION MODEL TRAINING")
    print("="*60)
    
    # Define data directories (relative to parent directory)
    base_path = os.path.join(os.path.dirname(__file__), '..')
    train_dirs = [
        os.path.join(base_path, 'data/image/train'),      # ← Main training folder
        os.path.join(base_path, 'data/image/matched')     # ← Additional training data
    ]
    test_dir = os.path.join(base_path, 'data/image/test')  # ← Testing folder (optional)
    
    # Load training data
    print("\n[1/6] Loading training data...")
    X_train, y_train = load_images_from_folders(train_dirs, img_size=IMG_SIZE)
    
    if len(X_train) == 0:
        print("Error: No training data found!")
        print(f"Please ensure images are in: {train_dirs}")
        return
    
    # Load or split test data
    if os.path.exists(test_dir):
        print("\n[2/6] Loading test data...")
        X_test, y_test = load_images_from_folders([test_dir], img_size=IMG_SIZE)
    else:
        print("\n[2/6] No test directory found, using 20% split from training...")
        X_train, X_test, y_train, y_test = train_test_split(
            X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
        )
    
    # Further split training into train and validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.15, random_state=42, stratify=y_train
    )
    
    print(f"\nDataset split:")
    print(f"  Training samples: {len(X_train)}")
    print(f"  Validation samples: {len(X_val)}")
    print(f"  Test samples: {len(X_test)}")
    
    # Compute class weights for imbalanced data
    class_weights = compute_class_weight(
        'balanced',
        classes=np.unique(y_train),
        y=y_train
    )
    class_weight_dict = dict(enumerate(class_weights))
    print(f"\nClass weights: {class_weight_dict}")
    
    # Create model
    print("\n[3/6] Creating model...")
    model = create_emotion_model(input_shape=(IMG_SIZE, IMG_SIZE, 1), num_classes=len(EMOTIONS))
    
    # Compile model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Print model summary
    model.summary()
    
    # Data augmentation for training
    print("\n[4/6] Setting up data augmentation...")
    train_datagen = ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.2,
        shear_range=0.2,
        fill_mode='nearest'
    )
    
    # Callbacks
    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),
        ModelCheckpoint(
            MODEL_PATH,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )
    ]
    
    # Ensure models directory exists
    os.makedirs('models', exist_ok=True)
    
    # Train model
    print("\n[5/6] Training model...")
    history = model.fit(
        train_datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        class_weight=class_weight_dict,
        callbacks=callbacks,
        verbose=1
    )
    
    # Evaluate on test set
    print("\n[6/6] Evaluating model...")
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest Accuracy: {test_acc*100:.2f}%")
    print(f"Test Loss: {test_loss:.4f}")
    
    # Make predictions on test set
    y_pred = model.predict(X_test, verbose=0)
    y_pred_classes = np.argmax(y_pred, axis=1)
    
    # Classification report
    from sklearn.metrics import classification_report, confusion_matrix
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_classes, target_names=EMOTIONS))
    
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred_classes)
    print(cm)
    
    # Plot training history
    plot_training_history(history)
    
    # Save final model
    model.save(MODEL_PATH)
    print(f"\n✓ Model saved to {MODEL_PATH}")
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    print(f"You can now run 'python live.py' for live emotion detection")
    

if __name__ == "__main__":
    train_model()
