"""
Live Emotion Detection System
Real-time facial emotion recognition using OpenCV and Deep Learning
"""

import cv2
import numpy as np
import pickle
import os
from tensorflow import keras
from tensorflow.keras.models import load_model
from PIL import Image

# Emotion labels (7 basic emotions)
EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

# Model path
MODEL_PATH = 'live_emotion_model.h5'

# Face detection using Haar Cascade
FACE_CASCADE_PATH = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'


class EmotionDetector:
    """Real-time emotion detection from webcam feed"""
    
    def __init__(self, model_path=MODEL_PATH):
        """Initialize the emotion detector"""
        self.model = None
        self.face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)
        self.emotions = EMOTIONS
        self.last_emotion = "neutral"  # Track last detected emotion
        
        # Load model if exists
        if os.path.exists(model_path):
            print(f"Loading model from {model_path}...")
            self.model = load_model(model_path)
            print("Model loaded successfully!")
        else:
            print(f"Warning: Model not found at {model_path}")
            print("Please train the model first using train_live_emotion.py")
    
    def preprocess_face(self, face_img):
        """Preprocess face image for model prediction"""
        # Resize to 48x48 (standard for emotion detection)
        face_img = cv2.resize(face_img, (48, 48))
        # Convert to grayscale if needed
        if len(face_img.shape) == 3:
            face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
        # Normalize pixel values
        face_img = face_img.astype('float32') / 255.0
        # Reshape for model input (batch_size, height, width, channels)
        face_img = np.expand_dims(face_img, axis=0)
        face_img = np.expand_dims(face_img, axis=-1)
        return face_img
    
    def detect_faces(self, frame):
        """Detect faces in frame using Haar Cascade"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        return faces, gray
    
    def predict_emotion(self, face_img):
        """Predict emotion from face image"""
        if self.model is None:
            return "No Model", 0.0
        
        # Preprocess face
        processed_face = self.preprocess_face(face_img)
        
        # Predict
        predictions = self.model.predict(processed_face, verbose=0)
        emotion_idx = np.argmax(predictions[0])
        confidence = predictions[0][emotion_idx]
        
        emotion = self.emotions[emotion_idx]
        return emotion, confidence
    
    def draw_results(self, frame, faces, gray):
        """Draw bounding boxes and emotion labels on frame"""
        for (x, y, w, h) in faces:
            # Extract face region
            face_roi = gray[y:y+h, x:x+w]
            
            # Predict emotion
            emotion, confidence = self.predict_emotion(face_roi)
            
            # Update last detected emotion
            self.last_emotion = emotion
            
            # Choose color based on emotion
            color = self.get_emotion_color(emotion)
            
            # Draw rectangle around face
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            
            # Prepare label text
            label = f"{emotion}: {confidence*100:.1f}%"
            
            # Draw label background
            label_size, baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x, y - label_size[1] - 10), 
                         (x + label_size[0], y), color, -1)
            
            # Draw label text
            cv2.putText(frame, label, (x, y - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Draw emotion on the bottom of face box as well
            cv2.putText(frame, emotion.upper(), (x, y + h + 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        return frame
    
    def get_emotion_color(self, emotion):
        """Get color for each emotion"""
        colors = {
            'angry': (0, 0, 255),      # Red
            'disgust': (0, 255, 0),     # Green
            'fear': (128, 0, 128),      # Purple
            'happy': (0, 255, 255),     # Yellow
            'neutral': (255, 255, 255), # White
            'sad': (255, 0, 0),         # Blue
            'surprise': (255, 165, 0)   # Orange
        }
        return colors.get(emotion, (255, 255, 255))
    
    def run(self):
        """Run live emotion detection"""
        print("Starting webcam...")
        print("Press 'q' to quit, 's' to take screenshot")
        
        # Initialize webcam
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open webcam")
            return
        
        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        frame_count = 0
        
        while True:
            # Read frame from webcam
            ret, frame = cap.read()
            
            if not ret:
                print("Error: Could not read frame")
                break
            
            frame_count += 1
            
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Detect faces
            faces, gray = self.detect_faces(frame)
            
            # Draw results
            if len(faces) > 0:
                frame = self.draw_results(frame, faces, gray)
            
            # Display info
            info_text = f"Faces: {len(faces)} | Frame: {frame_count}"
            cv2.putText(frame, info_text, (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Display instructions
            cv2.putText(frame, "Press 'q' to quit | 's' for screenshot", (10, frame.shape[0] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Show frame
            cv2.imshow('Live Emotion Detection', frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                print("Quitting...")
                break
            elif key == ord('s'):
                # Save screenshot
                filename = f"screenshot_{frame_count}.jpg"
                cv2.imwrite(filename, frame)
                print(f"Screenshot saved as {filename}")
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        print("Webcam stopped.")
        
        return self.last_emotion


def main():
    """Main function"""
    print("="*60)
    print("LIVE EMOTION DETECTION SYSTEM")
    print("="*60)
    
    # Create detector
    detector = EmotionDetector()
    
    # Run detection
    detector.run()


if __name__ == "__main__":
    main()
