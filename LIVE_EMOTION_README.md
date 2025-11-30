# Live Emotion Detection System

A real-time facial emotion recognition system using OpenCV for face detection and deep learning (TensorFlow/Keras) for emotion classification.

## Features

- **Real-time Emotion Detection**: Detects 7 basic emotions (angry, disgust, fear, happy, neutral, sad, surprise)
- **OpenCV Face Detection**: Uses Haar Cascade classifiers for fast face detection
- **Deep Learning Model**: Custom CNN architecture for accurate emotion recognition
- **Live Webcam Feed**: Real-time processing with bounding boxes and emotion labels
- **Color-coded Emotions**: Each emotion has a unique color for easy visualization
- **Screenshot Capability**: Save frames with detected emotions

## Requirements

```bash
pip install -r requirements.txt
```

Key dependencies:
- TensorFlow >= 2.13.0
- OpenCV >= 4.8.0
- NumPy
- Pillow
- scikit-learn
- matplotlib

## Quick Start

### 1. Prepare Your Data

Organize your emotion images in the following structure:

```
data/
  image/
    train/
      angry/
        image1.jpg
        image2.jpg
        ...
      disgust/
      fear/
      happy/
      neutral/
      sad/
      surprise/
    test/  (optional)
      angry/
      disgust/
      ...
```

### 2. Train the Model

Train the emotion recognition model on your dataset:

```bash
python train_live_emotion.py
```

This will:
- Load images from `data/image/train/` and `data/image/matched/`
- Create a CNN model with data augmentation
- Train for up to 50 epochs with early stopping
- Save the best model to `models/live_emotion_model.h5`
- Generate a training history plot

Training takes 10-60 minutes depending on your dataset size and hardware.

### 3. Run Live Detection

Once the model is trained, start the live emotion detection:

```bash
python live.py
```

**Controls:**
- Press `q` to quit
- Press `s` to save a screenshot

## Model Architecture

The emotion recognition model uses a CNN architecture inspired by mini-Xception:

- 4 convolutional blocks with batch normalization and dropout
- Max pooling for spatial reduction
- Dense layers with regularization
- Softmax output for 7 emotion classes

**Input:** 48x48 grayscale images  
**Output:** 7 emotion probabilities

## How It Works

1. **Face Detection**: Haar Cascade detects faces in each frame
2. **Preprocessing**: Detected faces are resized to 48x48 and normalized
3. **Emotion Prediction**: CNN model predicts emotion with confidence score
4. **Visualization**: Bounding box and label drawn on the frame

## Performance Tips

- **GPU Acceleration**: TensorFlow will automatically use GPU if available
- **Lighting**: Good lighting improves face detection accuracy
- **Camera Position**: Position your face 2-3 feet from the camera
- **Face Size**: Larger faces are detected more reliably

## Customization

### Change Detection Sensitivity

Edit `live.py` and modify the face detection parameters:

```python
faces = self.face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,      # Lower = more sensitive (1.05-1.3)
    minNeighbors=5,       # Higher = fewer false positives
    minSize=(30, 30)      # Minimum face size in pixels
)
```

### Adjust Model Parameters

Edit `train_live_emotion.py` to modify:

```python
IMG_SIZE = 48       # Image resolution
BATCH_SIZE = 32     # Training batch size
EPOCHS = 50         # Maximum training epochs
```

### Add More Emotions

To support additional emotions:

1. Update `EMOTIONS` list in both `live.py` and `train_live_emotion.py`
2. Add corresponding folders in `data/image/train/`
3. Retrain the model

## Troubleshooting

**Issue: "Model not found"**
- Run `train_live_emotion.py` first to create the model

**Issue: "Could not open webcam"**
- Check if another application is using the camera
- Try changing `cv2.VideoCapture(0)` to `cv2.VideoCapture(1)` for external webcam

**Issue: Low accuracy**
- Collect more training data (500+ images per emotion recommended)
- Ensure good lighting in training images
- Try training for more epochs

**Issue: No faces detected**
- Improve lighting conditions
- Move closer to the camera
- Adjust `scaleFactor` and `minNeighbors` parameters

## Dataset Recommendations

For best results, use public emotion datasets:

- **FER2013**: 35,000 images, 7 emotions
- **CK+**: Extended Cohn-Kanade dataset
- **JAFFE**: Japanese Female Facial Expression
- **AffectNet**: Large-scale emotion dataset

Or collect your own data ensuring:
- Various lighting conditions
- Different angles and distances
- Diverse demographics
- Balanced classes (similar number of images per emotion)

## License

This is a standalone emotion detection system created from scratch.

## Credits

- OpenCV for face detection
- TensorFlow/Keras for deep learning
- Haar Cascade classifiers for real-time detection

---

**Enjoy real-time emotion detection! 😊**
