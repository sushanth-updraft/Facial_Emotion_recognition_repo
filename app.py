import streamlit as st
import cv2
import numpy as np
import pickle
import os
import time
import random
from collections import Counter
from importlib import import_module
from rag_chatbot import init_client
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
client = Groq(api_key=GROQ_API_KEY)

try:
    keras_models = import_module('tensorflow.keras.models')
    load_model = keras_models.load_model
except ModuleNotFoundError:
    from keras.models import load_model
init_client(GROQ_API_KEY)
# ── MUST BE FIRST ─────────────────────────────────────────────
st.set_page_config(
    page_title="Emotion Aware Music System",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ── Load heavy models only once ───────────────────────────────
@st.cache_resource
def load_models():
    model = load_model('models/emotion_model_v2.keras')
    with open('models/label_encoder.pkl', 'rb') as f:
        label_encoder = pickle.load(f)
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    return model, label_encoder, face_cascade

# ── Constants ─────────────────────────────────────────────────
EMOTION_LABELS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
EMOTION_EMOJIS = {
    'angry': '😠', 'disgust': '🤢', 'fear': '😨',
    'happy': '😊', 'neutral': '😐', 'sad': '😢', 'surprise': '😮',
}
MUSIC_FOLDER = "music_folder"
SUPPORTED    = ('.mp3', '.wav', '.ogg', '.m4a')

# ── Session state ─────────────────────────────────────────────
if "emotion" not in st.session_state:
    st.session_state.emotion = "neutral"
if "confidence" not in st.session_state:
    st.session_state.confidence = 0.0
if "source" not in st.session_state:
    st.session_state.source = "face-only"
if "songs" not in st.session_state:
    st.session_state.songs = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "voting_pool" not in st.session_state:
    st.session_state.voting_pool = []
if "frame_count" not in st.session_state:
    st.session_state.frame_count = 0
if "phase" not in st.session_state:
    st.session_state.phase = 1
if "running" not in st.session_state:
    st.session_state.running = False
if "rl_weight" not in st.session_state:
    st.session_state.rl_weight = 1.0
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = True
if "emotion_buffer" not in st.session_state:
    st.session_state.emotion_buffer = []
if "show_chat_popup" not in st.session_state:
    st.session_state.show_chat_popup = False
if "chat_submitted"  not in st.session_state:
    st.session_state.chat_submitted  = False

# ── Theme ─────────────────────────────────────────────────────
if st.session_state.dark_mode:
    BG     = "#0d1117"
    CARD   = "#161b22"
    BORDER = "#30363d"
    TEXT   = "#f0f6fc"
    MUTED  = "#8b949e"
    ACCENT = "#58a6ff"
    GREEN  = "#3fb950"
    RED    = "#f85149"
    YELLOW = "#d29922"
else:
    BG     = "#ffffff"
    CARD   = "#f6f8fa"
    BORDER = "#d0d7de"
    TEXT   = "#1f2328"
    MUTED  = "#656d76"
    ACCENT = "#0969da"
    GREEN  = "#1a7f37"
    RED    = "#cf222e"
    YELLOW = "#9a6700"

# ── CSS ───────────────────────────────────────────────────────
st.markdown(f"""
<style>
.stApp {{ background-color: {BG}; color: {TEXT}; }}
.block-container {{ padding: 1rem 2rem !important; }}
#MainMenu, footer, header {{ visibility: hidden; }}
.card {{
    background: {CARD};
    border: 1px solid {BORDER};
    border-radius: 12px;
    padding: 16px;
    margin-bottom: 12px;
}}
.section-label {{
    font-size: 11px;
    color: {MUTED};
    text-transform: uppercase;
    letter-spacing: 0.5px;
    margin-bottom: 8px;
    font-weight: 500;
}}
.emotion-big {{
    text-align: center;
    padding: 16px 0;
}}
.chat-msg-bot {{
    background: {CARD};
    border: 1px solid {BORDER};
    border-radius: 12px 12px 12px 0;
    padding: 10px 14px;
    font-size: 13px;
    color: {TEXT};
    margin-bottom: 8px;
}}
.chat-msg-user {{
    background: {ACCENT}22;
    border: 1px solid {ACCENT}44;
    border-radius: 12px 12px 0 12px;
    padding: 10px 14px;
    font-size: 13px;
    color: {TEXT};
    margin-bottom: 8px;
    text-align: right;
}}
.song-item {{
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 10px;
    border-radius: 8px;
    border: 1px solid {BORDER};
    background: {BG};
    margin-bottom: 8px;
}}
.progress-track {{
    height: 6px;
    background: {BORDER};
    border-radius: 3px;
    overflow: hidden;
    margin-top: 6px;
}}
.progress-fill {{
    height: 100%;
    background: {GREEN};
    border-radius: 3px;
}}
</style>
""", unsafe_allow_html=True)

# ── Helper functions ──────────────────────────────────────────
def get_songs(emotion: str) -> list:
    folder = os.path.join(MUSIC_FOLDER, emotion.lower())
    if not os.path.exists(folder):
        return []
    files = [f for f in os.listdir(folder) if f.lower().endswith(SUPPORTED)]
    random.shuffle(files)
    return files[:5]

def predict_emotion(frame, model, face_cascade):
    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48)
    )
    if len(faces) == 0:
        return None, 0.0, frame
    for (x, y, w, h) in faces:
        face_crop       = gray[y:y+h, x:x+w]
        face_resized    = cv2.resize(face_crop, (48, 48))
        face_normalized = face_resized / 255.0
        face_input      = face_normalized.reshape(1, 48, 48, 1)
        prediction      = model.predict(face_input, verbose=0)
        idx             = np.argmax(prediction)
        emotion         = EMOTION_LABELS[idx]
        confidence      = float(prediction[0][idx])
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 100), 2)
        cv2.putText(frame, f"{emotion.upper()} {confidence*100:.0f}%",
                    (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,100), 2)
        return emotion, confidence, frame
    return None, 0.0, frame

def chat_with_groq(messages: list, emotion: str) -> str:
    try:
        from rag_chatbot import init_client, retrieve

        # Initialize client with our key
        init_client(GROQ_API_KEY)

        # Get last user message
        last_user_msg = None
        for msg in reversed(messages):
            if msg["role"] == "user":
                last_user_msg = msg["content"]
                break

        # RAG retrieval
        context_items = retrieve(emotion, query=last_user_msg, top_k=2)
        context = "\n".join(context_items)

        # Build messages with history
        groq_msgs = [
            {"role": "system", "content": (
                f"You are a warm, supportive music companion. "
                f"Detected emotion: {emotion.upper()}. "
                f"Use these suggestions naturally: {context}. "
                f"Keep responses short (2-3 sentences), empathetic, conversational."
            )}
        ]
        for msg in messages[-4:]:
            groq_msgs.append({
                "role":    msg["role"],
                "content": msg["content"]
            })

        from groq import Groq
        client   = Groq(api_key=GROQ_API_KEY)
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=groq_msgs,
            max_tokens=150,
            temperature=0.7,
        )
        return response.choices[0].message.content

    except Exception as e:
        return f"Chat error: {e}"

# ─────────────────────────────────────────────────────────────
#  UI
# ─────────────────────────────────────────────────────────────

# ── Header ────────────────────────────────────────────────────
h1, h2 = st.columns([3, 1])
with h1:
    st.markdown(f"""
    <div style="padding:14px 0;">
        <div style="font-size:22px; font-weight:600; color:{TEXT};">
            🎵 Emotion Aware Music System
        </div>
        <div style="font-size:12px; color:{MUTED}; margin-top:2px;">
            Real-time emotion detection · AI chat · Personalized music
        </div>
    </div>
    """, unsafe_allow_html=True)

with h2:
    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("🌙 Dark" if not st.session_state.dark_mode else "☀️ Light"):
        st.session_state.dark_mode = not st.session_state.dark_mode
        st.rerun()

st.markdown("---")

# ── Main layout ───────────────────────────────────────────────
webcam_col, chat_col = st.columns([7, 3])

# ─────────────────────────────────────────────────────────────
#  WEBCAM COLUMN
# ─────────────────────────────────────────────────────────────
with webcam_col:
    st.markdown('<div class="section-label">Webcam feed</div>', unsafe_allow_html=True)

    frame_placeholder = st.empty()
    phase_placeholder = st.empty()

    b1, b2, b3 = st.columns(3)
    with b1:
        start = st.button("▶️ Start", use_container_width=True)
    with b2:
        stop = st.button("⏹️ Stop", use_container_width=True)
    with b3:
        reset = st.button("🔄 Reset", use_container_width=True)

    if start:
        st.session_state.running      = True
        st.session_state.frame_count  = 0
        st.session_state.voting_pool  = []
        st.session_state.phase        = 1
        st.session_state.songs        = []
        st.session_state.chat_history = []
        st.session_state.emotion_buffer = []

    if stop:
        st.session_state.running = False

    if reset:
        for key in ["emotion", "confidence", "source", "songs", "chat_history",
                    "voting_pool", "frame_count", "phase", "running",
                    "rl_weight", "emotion_buffer"]:
            del st.session_state[key]
        st.rerun()

    st.markdown("---")

    # ── Emotion + Songs ───────────────────────────────────────
    emo_col, song_col = st.columns(2)

    with emo_col:
        st.markdown('<div class="section-label">Detected emotion</div>', unsafe_allow_html=True)
        emoji = EMOTION_EMOJIS.get(st.session_state.emotion, '😐')
        st.markdown(f"""
        <div class="card emotion-big">
            <div style="font-size:56px;">{emoji}</div>
            <div style="font-size:24px; font-weight:600; color:{TEXT}; margin-top:8px;">
                {st.session_state.emotion.upper()}
            </div>
            <div style="font-size:13px; color:{MUTED}; margin-top:4px;">
                {st.session_state.confidence*100:.0f}% confident
            </div>
            <div style="margin-top:8px;">
                <span style="background:{ACCENT}22; color:{ACCENT};
                border:1px solid {ACCENT}44; border-radius:20px;
                padding:4px 14px; font-size:12px;">
                    {st.session_state.source}
                </span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Voting log
        if st.session_state.voting_pool:
            vote_counts = Counter(st.session_state.voting_pool)
            st.markdown('<div class="section-label">Voting log</div>', unsafe_allow_html=True)
            for e, c in vote_counts.most_common():
                st.markdown(f"""
                <div style="display:flex; justify-content:space-between;
                font-size:12px; color:{MUTED}; margin-bottom:4px;">
                    <span>{EMOTION_EMOJIS.get(e,'')} {e}</span>
                    <span style="color:{TEXT}; font-weight:500;">{c} votes</span>
                </div>
                """, unsafe_allow_html=True)

        # Feedback
        if st.session_state.songs:
            st.markdown('<div class="section-label" style="margin-top:12px;">Did this match your mood?</div>', unsafe_allow_html=True)
            fb1, fb2 = st.columns(2)
            with fb1:
                if st.button("👍 Yes!", use_container_width=True):
                    st.session_state.rl_weight = min(
                        3.0, st.session_state.rl_weight * 0.99 + 0.1
                    )
                    st.success(f"✅ Reward! Weight: {st.session_state.rl_weight:.3f}")
            with fb2:
                if st.button("👎 No", use_container_width=True):
                    st.session_state.rl_weight = max(
                        0.1, st.session_state.rl_weight * 0.99 - 0.1
                    )
                    # Shuffle to get different songs
                    all_songs = get_songs(st.session_state.emotion)
                    # Remove current song and pick different ones
                    if len(all_songs) > 1:
                        current = st.session_state.songs[0] if st.session_state.songs else None
                        different = [s for s in all_songs if s != current]
                        random.shuffle(different)
                        st.session_state.songs = different[:5]
                    st.warning(f"❌ Penalty! Weight: {st.session_state.rl_weight:.3f}")
                    st.rerun()

            st.markdown(f"""
            <div style="font-size:12px; color:{MUTED}; margin-top:6px;">
                RL weight: <span style="color:{ACCENT}; font-weight:500;">
                {st.session_state.rl_weight:.3f}</span>
            </div>
            """, unsafe_allow_html=True)

        with song_col:
            st.markdown(f'<div class="section-label">🎵 Songs for {st.session_state.emotion}</div>', unsafe_allow_html=True)
            if st.session_state.songs:
                for i, song in enumerate(st.session_state.songs):
                    name = song.replace(".mp3","").replace(".wav","")[:30]
                    dot  = f'<span style="color:{GREEN};">●</span>' if i == 0 else ""
                    st.markdown(f"""
                    <div class="song-item">
                        <div style="width:26px; height:26px; border-radius:50%;
                        background:{ACCENT}22; color:{ACCENT}; font-size:12px;
                        font-weight:600; display:flex; align-items:center;
                        justify-content:center; flex-shrink:0;">{i+1}</div>
                        <div style="flex:1; min-width:0;">
                            <div style="font-size:12px; font-weight:500;
                            color:{TEXT}; white-space:nowrap; overflow:hidden;
                            text-overflow:ellipsis;">{name}</div>
                            <div style="font-size:11px; color:{MUTED};">Local</div>
                        </div>
                        {dot}
                    </div>
                    """, unsafe_allow_html=True)
    
                # ── Audio player ──────────────────────────────────────
                
                if "selected_index" not in st.session_state:
                    st.session_state.selected_index = 0

                selected_song = st.selectbox(
                    "Select song to play",
                    st.session_state.songs,
                    index=st.session_state.selected_index,
                    label_visibility="collapsed",
                    key="song_selector"
                )
                if selected_song:
                    audio_path = os.path.join(
                        MUSIC_FOLDER,
                        st.session_state.emotion.lower(),
                        selected_song
                    )
                    if os.path.exists(audio_path):
                        with open(audio_path, 'rb') as f:
                            audio_bytes = f.read()
                        st.audio(audio_bytes, format='audio/mp3')
                    else:
                        st.warning("Song file not found!")
            else:
                st.markdown(f"""
                <div class="card" style="text-align:center; padding:40px; color:{MUTED};">
                    <div style="font-size:32px;">🎵</div>
                    <div style="font-size:13px; margin-top:8px;">
                        Songs appear after detection
                    </div>
                </div>
                """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
#  CHAT COLUMN
# ─────────────────────────────────────────────────────────────
with chat_col:
    st.markdown('<div class="section-label">💬 Chat with us</div>', unsafe_allow_html=True)

    # Chat history
    if not st.session_state.chat_history:
        st.markdown("""
        <div class="card">
            <div class="chat-msg-bot">
                Hi! I'm your music companion. 
                Start the webcam and I'll help find the perfect songs for your mood! 🎵
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        chat_html = '<div class="card" style="max-height:350px; overflow-y:auto;">'
        for msg in st.session_state.chat_history:
            if msg["role"] == "assistant":
                chat_html += f'<div class="chat-msg-bot">{msg["content"]}</div>'
            else:
                chat_html += f'<div class="chat-msg-user">{msg["content"]}</div>'
        chat_html += '</div>'
        st.markdown(chat_html, unsafe_allow_html=True)

    # Input
    user_input = st.text_input(
        "Message",
        placeholder="Share how you feel...",
        label_visibility="collapsed"
    )
    if st.button("Send 💬", use_container_width=True):
        if user_input:
            st.session_state.chat_history.append(
                {"role": "user", "content": user_input}
            )
            with st.spinner("Thinking..."):
                reply = chat_with_groq(
                    st.session_state.chat_history,
                    st.session_state.emotion
                )
            st.session_state.chat_history.append(
                {"role": "assistant", "content": reply}
            )
            st.rerun()

    # Quick mood buttons
    st.markdown('<div class="section-label" style="margin-top:12px;">Quick mood</div>', unsafe_allow_html=True)
    qm1, qm2 = st.columns(2)
    moods = [
        ("😊 Happy", "happy"), ("😢 Sad",  "sad"),
        ("😠 Angry", "angry"), ("😐 Neutral", "neutral"),
        ("😨 Fear",  "fear"),  ("😮 Surprise", "surprise"),
    ]
    for i, (label, mood) in enumerate(moods):
        col = qm1 if i % 2 == 0 else qm2
        with col:
            if st.button(label, use_container_width=True, key=f"mood_{mood}"):
                st.session_state.emotion = mood
                st.session_state.songs   = get_songs(mood)
                st.rerun()

# ─────────────────────────────────────────────────────────────
#  WEBCAM LOOP
# ─────────────────────────────────────────────────────────────
# ── Chat popup after detection ────────────────────────────────
if st.session_state.show_chat_popup and not st.session_state.chat_submitted:
    st.markdown("---")
    st.markdown(f"""
    <div style="background:{CARD}; border:1px solid {ACCENT};
    border-radius:12px; padding:24px; text-align:center; margin:16px 0;">
        <div style="font-size:32px;">{EMOTION_EMOJIS.get(st.session_state.emotion,'😐')}</div>
        <div style="font-size:18px; font-weight:600; color:{TEXT}; margin:8px 0;">
            We detected: {st.session_state.emotion.upper()}
        </div>
        <div style="font-size:14px; color:{MUTED};">
            How are you really feeling today?
        </div>
    </div>
    """, unsafe_allow_html=True)

    user_feeling = st.text_input(
        "Your feelings",
        placeholder="Type how you feel right now...",
        label_visibility="collapsed",
        key="feeling_input"
    )

    col1, col2 = st.columns(2)
    with col1:
        if st.button("🎵 Find My Songs", use_container_width=True):
            if user_feeling:
                # Analyze with HuggingFace
                try:
                    from emotion_chat_engine import EmotionEngine
                    analyzer    = EmotionEngine()
                    text_result = analyzer.analyze_text(user_feeling)
                    text_emotion    = text_result['emotion']
                    text_confidence = text_result['confidence']

                    # Fusion
                    face_score = st.session_state.confidence * 0.4
                    text_score = text_confidence * 0.6

                    if text_score > face_score:
                        final_emotion = text_emotion
                        source        = "text-dominant"
                    elif text_emotion == st.session_state.emotion:
                        final_emotion = st.session_state.emotion
                        source        = "both-agree"
                    else:
                        final_emotion = st.session_state.emotion
                        source        = "face-dominant"

                    st.session_state.emotion = final_emotion
                    st.session_state.source  = source
                    st.session_state.songs   = get_songs(final_emotion)

                    # Add to chat
                    st.session_state.chat_history.append(
                        {"role": "user", "content": user_feeling}
                    )
                    reply = chat_with_groq(
                        st.session_state.chat_history,
                        final_emotion
                    )
                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": reply}
                    )
                except Exception as e:
                    st.error(f"Analysis error: {e}")

            st.session_state.chat_submitted  = True
            st.session_state.show_chat_popup = False
            st.rerun()

    with col2:
        if st.button("Skip →", use_container_width=True):
            st.session_state.chat_submitted  = True
            st.session_state.show_chat_popup = False
            st.rerun()
FPS          = 10
DELAY_FRAMES = FPS * 5
VOTE_FRAMES  = FPS * 7
TOTAL_FRAMES = DELAY_FRAMES + VOTE_FRAMES

if st.session_state.running:
    model, label_encoder, face_cascade = load_models()
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    while st.session_state.running:
        ret, frame = cap.read()
        if not ret:
            break

        frame   = cv2.flip(frame, 1)
        emotion, confidence, frame = predict_emotion(frame, model, face_cascade)

        if emotion:
            st.session_state.emotion_buffer.append(emotion)
            if len(st.session_state.emotion_buffer) > 15:
                st.session_state.emotion_buffer.pop(0)

            dominant = Counter(st.session_state.emotion_buffer).most_common(1)[0][0]
            st.session_state.emotion    = dominant
            st.session_state.confidence = confidence
            st.session_state.frame_count += 1
            fc = st.session_state.frame_count

            # Phase 1 — delay
            if fc < DELAY_FRAMES:
                remaining = int((DELAY_FRAMES - fc) / FPS) + 1
                progress  = fc / DELAY_FRAMES * 100
                phase_placeholder.markdown(f"""
                <div class="card">
                    <div style="font-size:13px; color:{YELLOW};">
                        ⏳ Getting ready... {remaining}s
                    </div>
                    <div class="progress-track">
                        <div class="progress-fill" style="width:{progress:.0f}%;
                        background:{YELLOW};"></div>
                    </div>
                    <div style="font-size:11px; color:{MUTED}; margin-top:4px;">
                        Please face the camera naturally
                    </div>
                </div>
                """, unsafe_allow_html=True)

            # Phase 2 — voting
            elif fc < TOTAL_FRAMES:
                elapsed      = fc - DELAY_FRAMES
                seconds_done = int(elapsed / FPS)
                progress     = elapsed / VOTE_FRAMES * 100

                if fc % FPS == 0:
                    st.session_state.voting_pool.append(dominant)

                vote_counts = Counter(st.session_state.voting_pool)
                summary     = " | ".join([f"{e}:{c}" for e, c in vote_counts.most_common(3)])

                phase_placeholder.markdown(f"""
                <div class="card">
                    <div style="font-size:13px; color:{GREEN};">
                        🗳️ Reading mood... {seconds_done}/7s
                    </div>
                    <div class="progress-track">
                        <div class="progress-fill" style="width:{progress:.0f}%;"></div>
                    </div>
                    <div style="font-size:11px; color:{MUTED}; margin-top:4px;">
                        {summary}
                    </div>
                </div>
                """, unsafe_allow_html=True)

            # Phase 3 — done
            elif fc >= TOTAL_FRAMES and st.session_state.phase != 3:
                st.session_state.phase = 3
                if st.session_state.voting_pool:
                    vote_counts      = Counter(st.session_state.voting_pool)
                    majority_emotion = vote_counts.most_common(1)[0][0]
                    majority_count   = vote_counts.most_common(1)[0][1]
                    majority_conf    = majority_count / len(st.session_state.voting_pool)

                    st.session_state.emotion    = majority_emotion
                    st.session_state.confidence = majority_conf
                    st.session_state.source     = "face-voting"
                    st.session_state.songs      = get_songs(majority_emotion)
                    st.session_state.running    = False
                    st.session_state.show_chat_popup = True

                    # Auto chat message
                    if not st.session_state.chat_history:
                        reply = chat_with_groq(
                            [{"role": "user",
                              "content": f"Emotion detected: {majority_emotion}. Start warmly."}],
                            majority_emotion
                        )
                        st.session_state.chat_history.append(
                            {"role": "assistant", "content": reply}
                        )

                    cap.release()
                    st.rerun()
                    break

        # Show webcam frame
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)
        time.sleep(1 / FPS)

    cap.release()