"""
Simple Live Emotion Detection (No TensorFlow)
Uses Random Forest with HOG features
"""

import cv2
import numpy as np
import pickle
import os

# Emotion labels
EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprised']

# Model path
MODEL_PATH = 'models/live_emotion_model_rf.pkl'

# Face detection
FACE_CASCADE_PATH = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'


class SimpleEmotionDetector:
    """Real-time emotion detection using traditional ML"""
    
    def __init__(self, model_path=MODEL_PATH):
        """Initialize the detector"""
        self.model = None
        self.face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)
        self.emotions = EMOTIONS
        self.img_size = 48
        
        # Setup HOG descriptor
        win_size = (self.img_size, self.img_size)
        block_size = (16, 16)
        block_stride = (8, 8)
        cell_size = (8, 8)
        nbins = 9
        self.hog = cv2.HOGDescriptor(win_size, block_size, block_stride, cell_size, nbins)
        
        # Load model
        if os.path.exists(model_path):
            print(f"Loading model from {model_path}...")
            with open(model_path, 'rb') as f:
                self.model = pickle.load(f)
            print("Model loaded successfully!")
        else:
            print(f"Warning: Model not found at {model_path}")
            print("Please train the model first using train_simple_emotion.py")
    
    def extract_features(self, face_img):
        """Extract HOG features from face"""
        # Resize
        face_img = cv2.resize(face_img, (self.img_size, self.img_size))
        
        # Convert to grayscale if needed
        if len(face_img.shape) == 3:
            face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
        
        # Extract HOG features
        features = self.hog.compute(face_img)
        return features.flatten().reshape(1, -1)
    
    def detect_faces(self, frame):
        """Detect faces in frame"""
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
        """Predict emotion from face"""
        if self.model is None:
            return "No Model", 0.0
        
        # Extract features
        features = self.extract_features(face_img)
        
        # Predict
        emotion_idx = self.model.predict(features)[0]
        
        # Get probability (confidence)
        if hasattr(self.model, 'predict_proba'):
            probas = self.model.predict_proba(features)[0]
            confidence = probas[emotion_idx]
        else:
            confidence = 1.0
        
        emotion = self.emotions[emotion_idx]
        return emotion, confidence
    
    def draw_results(self, frame, faces, gray):
        """Draw bounding boxes and labels"""
        for (x, y, w, h) in faces:
            # Extract face
            face_roi = gray[y:y+h, x:x+w]
            
            # Predict
            emotion, confidence = self.predict_emotion(face_roi)
            
            # Get color
            color = self.get_emotion_color(emotion)
            
            # Draw rectangle
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            
            # Label
            label = f"{emotion}: {confidence*100:.1f}%"
            
            # Label background
            label_size, baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x, y - label_size[1] - 10), 
                         (x + label_size[0], y), color, -1)
            
            # Label text
            cv2.putText(frame, label, (x, y - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Emotion at bottom
            cv2.putText(frame, emotion.upper(), (x, y + h + 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        return frame
    
    def get_emotion_color(self, emotion):
        """Color for each emotion"""
        colors = {
            'angry': (0, 0, 255),
            'disgust': (0, 255, 0),
            'fear': (128, 0, 128),
            'happy': (0, 255, 255),
            'neutral': (255, 255, 255),
            'sad': (255, 0, 0),
            'surprised': (255, 165, 0)
        }
        return colors.get(emotion, (255, 255, 255))
    
    def run(self):
        """Run live detection"""
        print("Starting webcam...")
        print("Press 'q' to quit, 's' to screenshot")
        
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open webcam")
            return
        
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            
            if not ret:
                print("Error: Could not read frame")
                break
            
            frame_count += 1
            frame = cv2.flip(frame, 1)
            
            # Detect faces
            faces, gray = self.detect_faces(frame)
            
            # Draw results
            if len(faces) > 0:
                frame = self.draw_results(frame, faces, gray)
            
            # Info
            info = f"Faces: {len(faces)} | Frame: {frame_count}"
            cv2.putText(frame, info, (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Instructions
            cv2.putText(frame, "Press 'q' to quit | 's' for screenshot", 
                       (10, frame.shape[0] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Show
            cv2.imshow('Simple Emotion Detection (No TensorFlow)', frame)
            
            # Keys
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                print("Quitting...")
                break
            elif key == ord('s'):
                filename = f"screenshot_{frame_count}.jpg"
                cv2.imwrite(filename, frame)
                print(f"Screenshot saved: {filename}")
        
        cap.release()
        cv2.destroyAllWindows()
        print("Webcam stopped.")


def main():
    print("="*60)
    print("SIMPLE LIVE EMOTION DETECTION (No TensorFlow)")
    print("="*60)
    
    detector = SimpleEmotionDetector()
    detector.run()


if __name__ == "__main__":
    main()
