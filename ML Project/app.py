import streamlit as st
import joblib
import pandas as pd
import numpy as np
import altair as alt
import speech_recognition as sr
from io import BytesIO

# -------------------------------
# Load model and vectorizer
# -------------------------------
model = joblib.load("emotion_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# -------------------------------
# Emoji, color, GIF mapping & suggestions
# -------------------------------
emotion_emoji = {
    "neutral": "😐",
    "happiness": "😊",
    "sad": "😢",
    "surprise": "😲",
    "positive": "🤩",
    "negative": "😠"
}

color_map = {
    "neutral": "#E0E0E0",
    "happiness": "#FFD700",
    "sad": "#87CEFA",
    "surprise": "#FFA500",
    "positive": "#32CD32",
    "negative": "#FF6347"
}

gif_map = {
    "neutral": "https://media1.giphy.com/media/v1.Y2lkPTc5MGI3NjExaDU5eGt1dHMwbDVseXdzZnFtN2p2NWl1ajd3NjA0OTJoMG1oMW53MCZlcD12MV9pbnRlcm5hbF9naWZfYnlfaWQmY3Q9Zw/VdSFUiUicmy7L4UiNO/giphy.gif",
    "happiness":"https://media0.giphy.com/media/v1.Y2lkPTc5MGI3NjExYnF0ZGRvY2V5enAzbXN5dHJqbWswdjVqMWpnMjJkc3hzOGF1eTRxMyZlcD12MV9pbnRlcm5hbF9naWZfYnlfaWQmY3Q9Zw/Jq11rmNqtsYvDy5cHo/giphy.gif",
    "sad": "https://media4.giphy.com/media/v1.Y2lkPTc5MGI3NjExajY2MGUxeWJ2dmM3YzV5YzRxOGU4eGZjcjQ5cTUxcDNjZzlvcHA0dCZlcD12MV9pbnRlcm5hbF9naWZfYnlfaWQmY3Q9Zw/gfsQffBnuc6e096brx/giphy.gif",
    "surprise": "https://media3.giphy.com/media/v1.Y2lkPTc5MGI3NjExb2M1YXQ4amtkZzY2bzE0Z3F0d3gxYmYzN3VnaDBpY3E0ODh0c21mMyZlcD12MV9pbnRlcm5hbF9naWZfYnlfaWQmY3Q9Zw/5VKbvrjxpVJCM/giphy.gif",
    "positive": "https://media0.giphy.com/media/v1.Y2lkPTc5MGI3NjExNXdxdDg0Zm53YTFnZXI0ZW4xMnhtdHRuOGt3cnA5cHNmbGw0Zm9leSZlcD12MV9pbnRlcm5hbF9naWZfYnlfaWQmY3Q9Zw/UqpjszfpiOiLA0L5le/giphy.gif",
    "negative": "https://media1.giphy.com/media/v1.Y2lkPTc5MGI3NjExc252bHp4OHF6bnMydGNiY2IwZG05eWRmbmoyaGcwenhmMTVycXV6cCZlcD12MV9pbnRlcm5hbF9naWZfYnlfaWQmY3Q9Zw/eabb0SQsYllO0DxAqF/giphy.gif"
}

sound_map = {
    "neutral": "sound/neutral.mp3",
    "happiness": "sound/happy1.mp3",
    "sad": "sound/sad.mp3",
    "surprise": "sound/surprise.mp3",
    "positive": "sound/positive.mp3",
    "negative": "sound/negative.mp3"
}



suggestions = {
    "neutral": "Take a moment to relax and reflect😌",
    "happiness": "Spread your happiness further!🌟",
    "sad": "Go for a walk or listen to some music🎵",
    "surprise": "Wow! What just happened?🤯",
    "positive": "Great job! Keep up the good work💪",
    "negative": "Take a deep breath and stay calm🧘‍♂️"
}

# -------------------------------
# Streamlit Layout
# -------------------------------
st.set_page_config(page_title="🌟 Live Emotion Detection", layout="wide")
st.markdown("""
<style>
.stApp {background-color: #FAFAFA; color: #111111;}
.stTextInput>div>div>input, .stTextArea>div>div>textarea {height:50px; font-size:18px; border-radius:10px; padding:10px; background:#FFFFFF; color:#111111; border:1px solid #DDD;}
.stButton>button {background: linear-gradient(90deg, #ff8a00, #e52e71); color:white; font-size:18px; padding:10px 20px; border-radius:10px; transition: transform 0.2s;}
.stButton>button:hover {transform: scale(1.05);}
.prediction-container {display:flex; flex-wrap:wrap; justify-content:center; align-items:center; padding:25px; margin-bottom:25px; border-radius:20px; box-shadow:0 4px 16px rgba(0,0,0,0.1);}
.prediction-card {text-align:center; padding:15px; margin:10px; border-radius:20px;}
.emoji {display:inline-block; animation: bounce 1s infinite;}
@keyframes bounce {0%,100%{transform:translateY(0);}50%{transform:translateY(-15px);}}
.prediction-card img {max-width:150px; width:100%; border-radius:15px;}
.prob-bar {border-radius:10px;height:25px;margin-bottom:7px;background:#EEE;}
.prob-bar-fill {height:100%; text-align:right;padding-right:5px; color:white; border-radius:10px; transition: width 0.5s ease; background: linear-gradient(90deg, red, orange, yellow, green, blue, indigo, violet);}
</style>
""", unsafe_allow_html=True)


# -------------------------------
# 🌗 Theme Toggle
# -------------------------------
theme = st.radio("Choose theme:", ["🌞 Light", "🌙 Dark"], horizontal=True)

if theme == "🌙 Dark":
    st.markdown("""
        <style>
        .stApp {
            background-color: #121212;
            color: white;
        }
        .stTextInput>div>div>input, .stTextArea>div>div>textarea {
            background: #1E1E1E; color: white; border: 1px solid #444;
        }
        .stButton>button {
            background: linear-gradient(90deg, #6a11cb, #2575fc);
            color: white; border-radius: 10px;
        }
        </style>
    """, unsafe_allow_html=True)
else:
    st.markdown("""
        <style>
        .stApp {
            background-color: #FAFAFA;
            color: #111111;
        }
        .stTextInput>div>div>input, .stTextArea>div>div>textarea {
            background: #FFFFFF; color: #111111; border: 1px solid #DDD;
        }
        .stButton>button {
            background: linear-gradient(90deg, #ff8a00, #e52e71);
            color: white; border-radius: 10px;
        }
        </style>
    """, unsafe_allow_html=True)


st.title("🌟 Live Emotion Detection")
st.markdown("Type a sentence below and see the magic! ✨")

# -------------------------------
# Session State
# -------------------------------
if "history" not in st.session_state:
    st.session_state.history = []
if "points" not in st.session_state:
    st.session_state.points = 0
if "voice_text" not in st.session_state:
    st.session_state.voice_text = ""  # ye text area ka value store karega

# -------------------------------
# Input Area
# -------------------------------
col1, col2 = st.columns([1,1])
with col1:
    text = st.text_area("Type or speak here:", value=st.session_state.voice_text, height=120)


    # -------------------------------
    # Voice Input
    # -------------------------------
    if st.button("🎙️ Speak Now"):
        r = sr.Recognizer()
        try:
            with sr.Microphone() as source:
                st.info("Listening... Please speak now.")
                audio = r.listen(source, timeout=5, phrase_time_limit=2)
            
            voice_text = r.recognize_google(audio)
            st.session_state.voice_text = voice_text  # update session state
            st.success(f"📝 You said: {voice_text}")

        except Exception as e:
            st.warning(f"⚠️ Could not recognize speech: {e}")


            
    # -------------------------------
    # Predict Emotion
    # -------------------------------
    if st.button("Predict Emotion"):
        if text.strip():
            X = vectorizer.transform([text])
            result = model.predict(X)[0]
            probs = model.predict_proba(X)[0]
            classes = model.classes_
            confidence = max(probs)
            emoji = emotion_emoji.get(result, "")
            bg_color = color_map.get(result, "#FFFFFF")
            gif_url = gif_map.get(result, "")
            
            # Update points for positive sentences
            if result in ["happiness","positive"]:
                st.session_state.points += 10

            # Emoji bounce speed based on confidence
            speed = max(0.5, 2 - confidence)
            emoji_size = 40 + int(confidence*60)


            # Play emotion sound (local file)
            sound_path = sound_map.get(result)
            if sound_path:
                with open(sound_path, "rb") as audio_file:
                    audio_bytes = audio_file.read()
                st.audio(audio_bytes, format="audio/mp3", autoplay=True)

            # Display prediction
            st.markdown(
                f"""
                <style>
                .emoji {{animation: bounce {speed}s infinite;}}
                </style>
                <div class='prediction-container' style='background: linear-gradient(135deg, {bg_color}, #FFFFFF);'>
                    <div class='prediction-card'>
                        <h2>{result.capitalize()}</h2>
                        <div class='emoji' style='font-size:{emoji_size}px'>{emoji}</div>
                        <p>{suggestions.get(result)}</p>
                    </div>
                    <div class='prediction-card'>
                        {f'<img src={gif_url}>' if gif_url else ''}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            # Probability bars
            st.markdown("### 🌈 Prediction Probabilities")
            for cls, prob in zip(classes, probs):
                bar_length = int(prob*100)
                st.markdown(
                    f"""
                    <div style='font-size:16px;margin-bottom:5px;'>{emotion_emoji.get(cls,'')} {cls.capitalize()}: {prob*100:.1f}%</div>
                    <div class='prob-bar'>
                        <div class='prob-bar-fill' style='width:{bar_length}%;'></div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            # Add to history
            st.session_state.history.append({
                "Text": text,
                "Emotion": result,
                "Emoji": emoji,
                "Confidence": f"{confidence:.2f}"
            })

        else:
            st.warning("Please enter some text!")

    # -------------------------------
    # History & Analytics
    # -------------------------------
    with col2:
        if st.session_state.history:
            st.markdown(f"### 📝 Prediction History (Points: {st.session_state.points})")
            df = pd.DataFrame(st.session_state.history) 
            
            # Chat-style display
            for i,row in df.iterrows():
                st.markdown(f"""<div style='padding:10px;margin:5px;background:{color_map.get(row['Emotion'],'#EEE')};border-radius:10px;'><b>{row['Emoji']}
{row['Emotion'].capitalize()}:</b> {row['Text']}
                </div>""", unsafe_allow_html=True)

            # Emotion Analytics chart
            chart = alt.Chart(df).mark_bar().encode(
                x='Emotion',
                y='count()',
                color='Emotion'
            )
            st.altair_chart(chart, use_container_width=True)

        # Clear history button
        if st.button("Clear History"):
            st.session_state.history = []
            st.session_state.points = 0
            st.success("Prediction history cleared!")

        
        # Check points
        if st.session_state.points >= 200:
            st.balloons()
            st.success("🌈 You’re an Emotion Champion!")
        elif st.session_state.points >= 100:
            st.success("🏆 You unlocked 'Joy Master' badge!")
        elif st.session_state.points >= 50:
            st.info("🎯 Level Up! Keep spreading positivity.")  
     