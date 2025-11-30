"""
Multimodal Emotion Detection System
Streamlit app with 4 modes: Live, Text, Recording, Image
"""

import streamlit as st
import cv2
import numpy as np
import os
import sys
from PIL import Image
import tempfile
try:
    from google import genai
    genai_old = None
except ImportError:
    try:
        import google.generativeai as genai_old
        genai = None
    except ImportError:
        genai = None
        genai_old = None
from pathlib import Path
import io
import base64

# Add project directory to path
project_dir = Path(__file__).parent
sys.path.insert(0, str(project_dir))

# Import live emotion detector
from live import EmotionDetector, EMOTIONS

# Configure Gemini API
GOOGLE_API_KEY = "AIzaSyBZqMRvj3nI49PP3gd_uZjVfqzrDnYYV6E"
client = None

if GOOGLE_API_KEY:
    try:
        # Try new SDK first
        if genai:
            client = genai.Client(api_key=GOOGLE_API_KEY)
        elif genai_old:
            # Fallback to old SDK
            genai_old.configure(api_key=GOOGLE_API_KEY)
    except Exception as e:
        st.error(f"Error configuring Gemini: {e}")

# Emotion colors for visualization
EMOTION_COLORS = {
    'angry': '#FF0000',      # Red
    'disgust': '#00FF00',    # Green
    'fear': '#800080',       # Purple
    'happy': '#FFFF00',      # Yellow
    'neutral': '#FFFFFF',    # White
    'sad': '#0000FF',        # Blue
    'surprise': '#FFA500'    # Orange
}

# Emotion emojis
EMOTION_EMOJIS = {
    'angry': '😠',
    'disgust': '🤢',
    'fear': '😨',
    'happy': '😊',
    'neutral': '😐',
    'sad': '😢',
    'surprise': '😲'
}


def get_emotion_image(emotion):
    """Generate a colored image representing the emotion"""
    color = EMOTION_COLORS.get(emotion.lower(), '#FFFFFF')
    # Convert hex to RGB
    color = color.lstrip('#')
    rgb = tuple(int(color[i:i+2], 16) for i in (0, 2, 4))
    
    # Create colored image
    img = np.zeros((300, 300, 3), dtype=np.uint8)
    img[:] = rgb
    
    return img


def analyze_text_with_gemini(text):
    """Use Gemini to analyze text sentiment and predict emotion"""
    if not GOOGLE_API_KEY:
        return "neutral", "Please set GOOGLE_API_KEY environment variable"
    
    try:
        prompt = f"""Analyze the emotion/sentiment in the following text and respond with ONLY ONE of these emotions: 
angry, disgust, fear, happy, neutral, sad, surprise

Text: "{text}"

Respond with just the emotion word in lowercase, nothing else."""
        
        if client:
            # New SDK
            response = client.models.generate_content(
                model='gemini-2.0-flash-exp',
                contents=prompt
            )
        elif genai_old:
            # Old SDK fallback
            model = genai_old.GenerativeModel('gemini-pro')
            response = model.generate_content(prompt)
        else:
            return "neutral", "Gemini SDK not available"
        
        emotion = response.text.strip().lower()
        
        # Validate emotion
        if emotion not in EMOTIONS:
            emotion = "neutral"
        
        return emotion, f"Detected emotion: {emotion}"
    except Exception as e:
        return "neutral", f"Error: {str(e)}"


def analyze_audio_with_gemini(audio_file):
    """Use Gemini to analyze audio recording and predict emotion"""
    if not GOOGLE_API_KEY:
        return "neutral", "Please set GOOGLE_API_KEY environment variable"
    
    try:
        # Note: Gemini Pro doesn't support audio directly yet
        # This is a placeholder for when multimodal audio support is available
        # For now, we'll return a message
        return "neutral", "Audio analysis with Gemini is not yet supported. Please use text or image mode."
    except Exception as e:
        return "neutral", f"Error: {str(e)}"


def analyze_image_with_gemini(image):
    """Use Gemini Vision to analyze image and predict emotion"""
    if not GOOGLE_API_KEY:
        return "neutral", "Please set GOOGLE_API_KEY environment variable"
    
    try:
        prompt = """Analyze the facial expression or overall mood in this image and respond with ONLY ONE of these emotions:
angry, disgust, fear, happy, neutral, sad, surprise

Look at facial expressions, body language, and overall context. Respond with just the emotion word in lowercase, nothing else."""
        
        if client:
            # New SDK
            response = client.models.generate_content(
                model='gemini-2.0-flash-exp',
                contents=[prompt, image]
            )
        elif genai_old:
            # Old SDK fallback
            model = genai_old.GenerativeModel('gemini-1.5-flash')
            response = model.generate_content([prompt, image])
        else:
            return "neutral", "Gemini SDK not available"
        
        emotion = response.text.strip().lower()
        
        # Validate emotion
        if emotion not in EMOTIONS:
            emotion = "neutral"
        
        return emotion, f"Detected emotion: {emotion}"
    except Exception as e:
        return "neutral", f"Error: {str(e)}"


def main():
    st.set_page_config(
        page_title="Emotion Detection System",
        page_icon="😊",
        layout="wide"
    )
    
    st.title("🎭 Multimodal Emotion Detection System")
    st.markdown("---")
    
    # Sidebar for mode selection
    st.sidebar.title("Navigation")
    mode = st.sidebar.radio(
        "Select Detection Mode:",
        ["🎥 Live Camera", "📝 Text Analysis", "🎙️ Audio Recording", "🖼️ Image Upload"]
    )
    
    st.sidebar.markdown("---")
    st.sidebar.info("""
    **Available Emotions:**
    - 😠 Angry
    - 🤢 Disgust
    - 😨 Fear
    - 😊 Happy
    - 😐 Neutral
    - 😢 Sad
    - 😲 Surprise
    """)
    
    # Main content based on selected mode
    if mode == "🎥 Live Camera":
        show_live_mode()
    elif mode == "📝 Text Analysis":
        show_text_mode()
    elif mode == "🎙️ Audio Recording":
        show_audio_mode()
    elif mode == "🖼️ Image Upload":
        show_image_mode()


def show_live_mode():
    """Live camera emotion detection mode"""
    st.header("🎥 Live Camera Emotion Detection")
    st.write("Real-time facial emotion recognition using your webcam")
    
    st.info("""
    **Instructions:**
    1. Click the button below to start the camera
    2. The system will detect faces and predict emotions in real-time
    3. Press 'q' in the camera window to quit
    4. Press 's' to save a screenshot
    """)
    
    if st.button("🚀 Start Live Detection", type="primary"):
        with st.spinner("Initializing camera..."):
            try:
                detector = EmotionDetector()
                st.success("Camera initialized! A new window will open.")
                st.warning("⚠️ Press 'q' in the camera window to stop")
                detector.run()
                st.success("✅ Live detection completed!")
            except Exception as e:
                st.error(f"Error: {str(e)}")
                st.info("Make sure you have a webcam connected and the model is trained.")


def show_text_mode():
    """Text sentiment analysis mode using Gemini"""
    st.header("📝 Text Sentiment Analysis")
    st.write("Analyze emotions in text using Google Gemini AI")
    
    # API Key status
    if GOOGLE_API_KEY:
        st.success("✅ Gemini API Key configured")
    else:
        st.error("❌ GOOGLE_API_KEY not set. Please set it as an environment variable.")
        st.code("$env:GOOGLE_API_KEY='your-api-key-here'", language="powershell")
    
    # Text input
    text_input = st.text_area(
        "Enter text to analyze:",
        height=150,
        placeholder="Type or paste your text here..."
    )
    
    if st.button("🔍 Analyze Emotion", type="primary", disabled=not text_input):
        if text_input.strip():
            with st.spinner("Analyzing text with Gemini AI..."):
                emotion, message = analyze_text_with_gemini(text_input)
                
                st.success(message)
                
                # Display results
                col1, col2 = st.columns([1, 2])
                
                with col1:
                    st.subheader("Detected Emotion")
                    st.markdown(f"## {EMOTION_EMOJIS.get(emotion, '😐')} {emotion.upper()}")
                    st.markdown(f"**Color:** {EMOTION_COLORS.get(emotion, '#FFFFFF')}")
                
                with col2:
                    st.subheader("Emotion Visualization")
                    emotion_img = get_emotion_image(emotion)
                    st.image(emotion_img, caption=f"{emotion.capitalize()} Emotion", use_container_width=True)


def show_audio_mode():
    """Audio recording emotion detection using Gemini"""
    st.header("🎙️ Audio Recording Emotion Detection")
    st.write("Analyze emotions in audio recordings using Google Gemini AI")
    
    # API Key status
    if GOOGLE_API_KEY:
        st.success("✅ Gemini API Key configured")
    else:
        st.error("❌ GOOGLE_API_KEY not set. Please set it as an environment variable.")
        st.code("$env:GOOGLE_API_KEY='your-api-key-here'", language="powershell")
    
    st.info("""
    **Note:** Direct audio analysis with Gemini is not yet fully supported.
    
    **Workaround:** You can:
    1. Use speech-to-text to convert audio to text
    2. Then use the Text Analysis mode to detect emotion
    """)
    
    # Audio file upload
    audio_file = st.file_uploader("Upload audio file", type=['wav', 'mp3', 'ogg', 'm4a'])
    
    if audio_file is not None:
        st.audio(audio_file)
        
        if st.button("🔍 Analyze Audio", type="primary"):
            with st.spinner("Processing audio..."):
                emotion, message = analyze_audio_with_gemini(audio_file)
                
                st.warning(message)
                
                # Display placeholder results
                col1, col2 = st.columns([1, 2])
                
                with col1:
                    st.subheader("Detected Emotion")
                    st.markdown(f"## {EMOTION_EMOJIS.get(emotion, '😐')} {emotion.upper()}")
                
                with col2:
                    st.subheader("Emotion Visualization")
                    emotion_img = get_emotion_image(emotion)
                    st.image(emotion_img, caption=f"{emotion.capitalize()} Emotion", use_container_width=True)


def show_image_mode():
    """Image emotion detection using Gemini Vision"""
    st.header("🖼️ Image Emotion Detection")
    st.write("Analyze emotions in images using Google Gemini Vision AI")
    
    # API Key status
    if GOOGLE_API_KEY:
        st.success("✅ Gemini API Key configured")
    else:
        st.error("❌ GOOGLE_API_KEY not set. Please set it as an environment variable.")
        st.code("$env:GOOGLE_API_KEY='your-api-key-here'", language="powershell")
    
    # Image upload
    uploaded_file = st.file_uploader(
        "Upload an image",
        type=['jpg', 'jpeg', 'png', 'webp'],
        help="Upload an image containing faces or emotional content"
    )
    
    if uploaded_file is not None:
        # Display uploaded image
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_container_width=True)
        
        if st.button("🔍 Analyze Image", type="primary"):
            with st.spinner("Analyzing image with Gemini Vision AI..."):
                emotion, message = analyze_image_with_gemini(image)
                
                st.success(message)
                
                # Display results
                col1, col2 = st.columns([1, 2])
                
                with col1:
                    st.subheader("Detected Emotion")
                    st.markdown(f"## {EMOTION_EMOJIS.get(emotion, '😐')} {emotion.upper()}")
                    st.markdown(f"**Color:** {EMOTION_COLORS.get(emotion, '#FFFFFF')}")
                
                with col2:
                    st.subheader("Emotion Visualization")
                    emotion_img = get_emotion_image(emotion)
                    st.image(emotion_img, caption=f"{emotion.capitalize()} Emotion", use_container_width=True)


if __name__ == "__main__":
    main()
