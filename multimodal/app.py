"""
Enhanced Multimodal Emotion Detection System with Mood-Based Suggestions
Streamlit app with 4 modes: Live, Text, Recording, Image
"""

import streamlit as st
import cv2
import numpy as np
import os
import sys
from PIL import Image
import tempfile
from pathlib import Path
import io
import base64
import random
import time
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage

# Add project directory to path
project_dir = Path(__file__).parent
sys.path.insert(0, str(project_dir))

# Import live emotion detector
from live import EmotionDetector, EMOTIONS

# Configure API - IMPORTANT: Replace with your own API key
# Get your key from: https://makersuite.google.com/app/apikey
GOOGLE_API_KEY = "your-google-api-key-here"  # Replace this with your actual API key

# Initialize LangChain ChatGoogleGenerativeAI model
try:
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=GOOGLE_API_KEY,
        temperature=0.3
    )
except Exception as e:
    llm = None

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

# Animated Emotion Emojis (using Streamlit's native support)
EMOTION_EMOJIS = {
    'angry': '😠',
    'disgust': '🤢', 
    'fear': '😨',
    'happy': '😊',
    'neutral': '😐',
    'sad': '😢',
    'surprise': '😲'
}

# Mood-based suggestions
MOOD_SUGGESTIONS = {
    'happy': [
        "🎵 Listen to upbeat music",
        "📞 Share your happiness with friends",
        "🎉 Plan a celebration",
        "📝 Journal about what's making you happy",
        "🌳 Go for a walk in nature",
        "🎨 Express yourself creatively",
        "📚 Read an inspiring book",
        "🍦 Treat yourself to something nice"
    ],
    'sad': [
        "🎵 Listen to comforting music",
        "📞 Talk to a friend or loved one",
        "🎬 Watch a favorite movie",
        "📖 Read an uplifting book",
        "🧘 Practice mindfulness meditation",
        "✍️ Write about your feelings",
        "🌅 Watch a beautiful sunset",
        "🍵 Drink warm tea in a cozy spot"
    ],
    'angry': [
        "🥊 Physical exercise or workout",
        "🧘 Deep breathing exercises",
        "🎵 Listen to calming music",
        "✍️ Write down what's bothering you",
        "🚶 Go for a brisk walk",
        "💧 Drink cold water",
        "🎨 Creative expression through art",
        "📖 Read something inspiring"
    ],
    'fear': [
        "🧘 Practice grounding techniques",
        "📝 Write down your fears",
        "📞 Talk to someone you trust",
        "🎵 Listen to soothing music",
        "📚 Educate yourself about the fear",
        "🌳 Spend time in nature",
        "🎬 Watch something comforting",
        "💪 Practice positive self-talk"
    ],
    'surprise': [
        "📝 Process what happened",
        "📞 Share the surprise with others",
        "🧘 Take deep breaths to process",
        "🎵 Listen to music that matches your mood",
        "✍️ Journal about the experience",
        "🚶 Go for a reflective walk",
        "☕ Have a calming beverage",
        "📖 Read something engaging"
    ],
    'disgust': [
        "🌳 Get fresh air",
        "🧘 Practice mindfulness",
        "🎵 Listen to cleansing music",
        "✍️ Write about what caused the feeling",
        "🚶 Change your environment",
        "📖 Read something uplifting",
        "🎨 Engage in creative activity",
        "🍵 Drink herbal tea"
    ],
    'neutral': [
        "🎵 Listen to your favorite music",
        "📚 Read an interesting book",
        "🚶 Go for a walk",
        "🎨 Try a creative hobby",
        "📞 Connect with friends",
        "🍳 Cook a new recipe",
        "🎬 Watch a movie or documentary",
        "🧘 Practice meditation"
    ]
}

def get_animated_emoji(emotion):
    """Return animated emoji based on emotion"""
    return EMOTION_EMOJIS.get(emotion.lower(), '😐')

def get_mood_suggestions(emotion, num_suggestions=5):
    """Get personalized suggestions based on detected emotion"""
    emotion_lower = emotion.lower()
    
    if emotion_lower not in MOOD_SUGGESTIONS:
        emotion_lower = 'neutral'
    
    suggestions = MOOD_SUGGESTIONS[emotion_lower].copy()
    random.shuffle(suggestions)
    
    return suggestions[:num_suggestions]

def display_emotion_with_animation(emotion):
    """Display emotion with animated emoji and color"""
    emoji = get_animated_emoji(emotion)
    color = EMOTION_COLORS.get(emotion.lower(), '#FFFFFF')
    
    st.markdown(f"""
    <div style="text-align: center; padding: 20px; background-color: {color}20; border-radius: 15px; border: 2px solid {color};">
        <h1 style="font-size: 4rem; margin: 0;">{emoji}</h1>
        <h2 style="color: {color}; margin: 10px 0;">{emotion.upper()}</h2>
    </div>
    """, unsafe_allow_html=True)

def display_suggestions_with_progress(emotion):
    """Display mood-based suggestions"""
    st.subheader("🎯 Personalized Suggestions for You")
    
    suggestions = get_mood_suggestions(emotion)
    
    for i, suggestion in enumerate(suggestions, 1):
        # Create a simple card visualization
        progress_color = EMOTION_COLORS.get(emotion.lower(), '#808080')
        
        st.markdown(f"""
        <div style="margin: 15px 0; padding: 15px; background-color: {progress_color}20; 
                    border-radius: 10px; border-left: 4px solid {progress_color};">
            <span style="font-size: 16px; font-weight: bold;">{suggestion}</span>
        </div>
        """, unsafe_allow_html=True)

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
    """Analyze text sentiment and predict emotion"""
    if not llm:
        return "neutral", "Model not initialized"
    
    try:
        prompt = f"""Analyze the emotion/sentiment in the following text and respond with ONLY ONE of these emotions: 
angry, disgust, fear, happy, neutral, sad, surprise

Text: "{text}"

Respond with just the emotion word in lowercase, nothing else."""
        
        message = HumanMessage(content=prompt)
        response = llm.invoke([message])
        
        emotion = response.content.strip().lower()
        
        # Validate emotion
        if emotion not in EMOTIONS:
            emotion = "neutral"
        
        return emotion, f"Detected emotion: {emotion}"
    except Exception as e:
        return "neutral", f"Error: {str(e)}"

def analyze_audio_with_gemini(audio_file):
    """Analyze audio recording and predict emotion"""
    if not llm:
        return "neutral", "Model not initialized"
    
    try:
        # Note: Gemini Pro doesn't support audio directly yet
        # This is a placeholder for when multimodal audio support is available
        # For now, we'll return a message
        return "neutral", "Audio analysis is not yet supported. Please use text or image mode."
    except Exception as e:
        return "neutral", f"Error: {str(e)}"

def analyze_image_with_gemini(image):
    """Analyze image and predict emotion"""
    if not llm:
        return "neutral", "Model not initialized"
    
    try:
        # Convert PIL Image to base64
        buffered = io.BytesIO()
        image.save(buffered, format="PNG")
        img_base64 = base64.b64encode(buffered.getvalue()).decode()
        
        prompt = """Analyze the facial expression or overall mood in this image and respond with ONLY ONE of these emotions:
angry, disgust, fear, happy, neutral, sad, surprise

Look at facial expressions, body language, and overall context. Respond with just the emotion word in lowercase, nothing else."""
        
        # Create multimodal message with image
        message = HumanMessage(
            content=[
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": f"data:image/png;base64,{img_base64}"
                }
            ]
        )
        
        response = llm.invoke([message])
        emotion = response.content.strip().lower()
        
        # Validate emotion
        if emotion not in EMOTIONS:
            emotion = "neutral"
        
        return emotion, f"Detected emotion: {emotion}"
    except Exception as e:
        return "neutral", f"Error: {str(e)}"

def main():
    st.set_page_config(
        page_title="Enhanced Emotion Detection System",
        page_icon="😊",
        layout="wide"
    )
    
    st.title("🎭 Enhanced Multimodal Emotion Detection System")
    st.markdown("---")
    
    # Sidebar for mode selection
    st.sidebar.title("Navigation")
    mode = st.sidebar.radio(
        "Select Detection Mode:",
        ["🎥 Live Camera", "📝 Text Analysis", "🎙 Audio Recording", "🖼 Image Upload"]
    )
    
    st.sidebar.markdown("---")
    st.sidebar.info("""
    *Available Emotions:*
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
    elif mode == "🎙 Audio Recording":
        show_audio_mode()
    elif mode == "🖼 Image Upload":
        show_image_mode()

def show_live_mode():
    """Live camera emotion detection mode"""
    st.header("🎥 Live Camera Emotion Detection")
    st.write("Real-time facial emotion recognition using your webcam")
    
    st.info("""
    *Instructions:*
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
                st.warning("⚠ Press 'q' in the camera window to stop")
                
                # Run detection and get last detected emotion
                detected_emotion = detector.run()
                
                st.success("✅ Live detection completed!")
                
                # Display the last detected emotion with animation
                display_emotion_with_animation(detected_emotion)
                
                # Display suggestions based on last detected emotion
                display_suggestions_with_progress(detected_emotion)
                
            except Exception as e:
                st.error(f"Error: {str(e)}")
                st.info("Make sure you have a webcam connected and the model is trained.")

def show_text_mode():
    """Text sentiment analysis mode using Gemini"""
    st.header("📝 Text Sentiment Analysis")
    st.write("Analyze emotions in your text and get personalized suggestions")
    
    # Text input
    text_input = st.text_area(
        "Enter text to analyze:",
        height=150,
        placeholder="Type or paste your text here..."
    )
    
    if st.button("🔍 Analyze Emotion", type="primary", disabled=not text_input):
        if text_input.strip():
            with st.spinner("Detecting emotion..."):
                emotion, message = analyze_text_with_gemini(text_input)
                
                st.success(message)
                
                # Display results with animation
                display_emotion_with_animation(emotion)
                
                # Display mood-based suggestions
                display_suggestions_with_progress(emotion)

def show_audio_mode():
    """Audio recording emotion detection using Gemini"""
    st.header("🎙 Audio Recording Emotion Detection")
    st.write("Analyze emotions in audio recordings")
    
    st.info("""
    *Note:* Direct audio analysis is not yet fully supported.
    
    *Workaround:* You can:
    1. Use speech-to-text to convert audio to text
    2. Then use the Text Analysis mode to detect emotion
    """)
    
    # Create tabs for upload and record audio
    tab1, tab2 = st.tabs(["📤 Upload Audio", "🎤 Record Audio"])
    
    with tab1:
        # Audio file upload
        audio_file = st.file_uploader("Upload audio file", type=['wav', 'mp3', 'ogg', 'm4a'])
        
        if audio_file is not None:
            st.audio(audio_file)
            
            if st.button("🔍 Analyze Audio", type="primary", key="analyze_upload_audio"):
                with st.spinner("Detecting emotion..."):
                    emotion, message = analyze_audio_with_gemini(audio_file)
                    
                    st.warning(message)
                    
                    # Display results with animation
                    display_emotion_with_animation(emotion)
                    
                    # Display mood-based suggestions
                    display_suggestions_with_progress(emotion)
    
    with tab2:
        # Record audio option
        st.info("Click the microphone icon below to start recording")
        recorded_audio = st.audio_input("Record your voice")
        
        if recorded_audio is not None:
            st.audio(recorded_audio)
            
            if st.button("🔍 Analyze Recording", type="primary", key="analyze_recorded_audio"):
                with st.spinner("Detecting emotion..."):
                    emotion, message = analyze_audio_with_gemini(recorded_audio)
                    
                    st.warning(message)
                    
                    # Display results with animation
                    display_emotion_with_animation(emotion)
                    
                    # Display mood-based suggestions
                    display_suggestions_with_progress(emotion)

def show_image_mode():
    """Image emotion detection using Gemini Vision"""
    st.header("🖼 Image Emotion Detection")
    st.write("Analyze emotions in images and get personalized suggestions")
    
    # Create tabs for upload and take photo
    tab1, tab2 = st.tabs(["📤 Upload Image", "📷 Take Photo"])
    
    with tab1:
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
            
            if st.button("🔍 Analyze Image", type="primary", key="analyze_upload"):
                with st.spinner("Detecting emotion..."):
                    emotion, message = analyze_image_with_gemini(image)
                    
                    st.success(message)
                    
                    # Display results with animation
                    display_emotion_with_animation(emotion)
                    
                    # Display mood-based suggestions
                    display_suggestions_with_progress(emotion)
    
    with tab2:
        # Take photo option
        camera_photo = st.camera_input("Take a photo")
        
        if camera_photo is not None:
            # Display captured photo
            image = Image.open(camera_photo)
            st.image(image, caption="Captured Photo", use_container_width=True)
            
            if st.button("🔍 Analyze Photo", type="primary", key="analyze_photo"):
                with st.spinner("Detecting emotion..."):
                    emotion, message = analyze_image_with_gemini(image)
                    
                    st.success(message)
                    
                    # Display results with animation
                    display_emotion_with_animation(emotion)
                    
                    # Display mood-based suggestions
                    display_suggestions_with_progress(emotion)

if __name__ == "__main__":
    main()