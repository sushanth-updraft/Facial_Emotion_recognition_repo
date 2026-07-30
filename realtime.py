import os
import time
import threading
import numpy as np
import pickle
import cv2
from collections import deque, Counter
from tensorflow.keras.models import load_model
from chat_popup import show_chat_popup
from spotify_client import SpotifyClient
from music_player import MusicPlayer
from feedback_popup import FeedbackEngine, show_feedback_popup
from memory_engine import MemoryEngine
from emotion_chat_engine import EmotionEngine

# ── Initialize components ─────────────────────────────────────
music    = SpotifyClient()
player   = MusicPlayer()
feedback = FeedbackEngine()
memory   = MemoryEngine()
analyzer = EmotionEngine()

# ── 1. Load model ─────────────────────────────────────────────
model = load_model('models/emotion_model_v2.keras')
print("✅ Model loaded successfully!")

# ── 2. Load label encoder ─────────────────────────────────────
with open('models/label_encoder.pkl', 'rb') as f:
    label_encoder = pickle.load(f)

emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

# ── 3. Load face detector ─────────────────────────────────────
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# ── 4. Emotion colors ─────────────────────────────────────────
COLORS = {
    'angry':    (0, 0, 255),
    'disgust':  (0, 128, 0),
    'fear':     (128, 0, 128),
    'happy':    (0, 255, 255),
    'neutral':  (200, 200, 200),
    'sad':      (255, 100, 50),
    'surprise': (0, 255, 128),
}

# ── 5. Timing constants ───────────────────────────────────────
FPS            = 30
DELAY_SECONDS  = 5
VOTING_SECONDS = 7
SMOOTHING_WIN  = 15

DELAY_FRAMES   = FPS * DELAY_SECONDS
VOTING_FRAMES  = FPS * VOTING_SECONDS
TOTAL_FRAMES   = DELAY_FRAMES + VOTING_FRAMES

# ── 6. State variables ────────────────────────────────────────
emotion_buffer   = deque(maxlen=SMOOTHING_WIN)
voting_pool      = []
frame_count      = 0
last_vote_frame  = 0
popup_shown      = False
final_fusion     = None
majority_emotion = None
majority_conf    = 0.0
dominant_emotion = 'neutral'
dominant_conf    = 0.0
current_songs    = []        # ← stores fetched songs

# ── 7. Fusion result callback ─────────────────────────────────
def on_fusion_result(fusion: dict):
    global final_fusion, current_songs
    final_fusion = fusion
    emotion      = fusion['final_emotion']

    print(f"\n🎵 Final emotion: {emotion.upper()}")
    print(f"   Source: {fusion['source']}")
    print(f"   Confidence: {fusion['final_confidence']*100:.0f}%")

    # Fetch song names for display
    time.sleep(0.5)
    songs = music.get_recommendations(emotion)
    if songs:
        current_songs = songs
        print(f"\n🎵 Songs for {emotion.upper()}:")
        for i, song in enumerate(songs, 1):
            print(f"  {i}. {song['name']} — {song['artist']}")

    # Play local song from music_folder
    player.play(emotion)

    # Log emotion to memory
    memory.log_session(emotion)

    # Check stress pattern
    if memory.check_stress_pattern():
        print("\n⚠️  Stress pattern detected!")
        print("   Switching to calming music...")
        player.play('fear')

    # Show feedback popup after 5 seconds
    
    def delayed_popup():
        time.sleep(5)
        song_name = os.path.basename(player.current_song) if player.current_song else "Unknown"
        show_feedback_popup(emotion, song_name, on_feedback)

    threading.Thread(target=delayed_popup, daemon=True).start()

    # Show feedback popup after 5 seconds
    def delayed_popup():
        time.sleep(5)
        song_name = os.path.basename(player.current_song) if player.current_song else "Unknown"
        show_feedback_popup(emotion, song_name, on_feedback)

    threading.Thread(target=delayed_popup, daemon=True).start()

# ── 8. Reset function ─────────────────────────────────────────
def reset_all():
    global frame_count, last_vote_frame, popup_shown
    global final_fusion, majority_emotion, majority_conf
    global dominant_emotion, dominant_conf, current_songs
    frame_count      = 0
    last_vote_frame  = 0
    popup_shown      = False
    final_fusion     = None
    majority_emotion = None
    majority_conf    = 0.0
    dominant_emotion = 'neutral'
    dominant_conf    = 0.0
    current_songs    = []
    emotion_buffer.clear()
    voting_pool.clear()
    print("\n🔄 Reset! Starting fresh detection...")

# ── Feedback callback ─────────────────────────────────────────
def on_feedback(emotion: str, accepted: bool):
    feedback.update(emotion, accepted)
    if not accepted:
        print("   Playing different song...")
        player.next_song(emotion)

# ── 9. Open webcam ────────────────────────────────────────────
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Could not open webcam.")
    exit()

print("✅ Webcam started!")
print("   [c] Manual chat   [r] Reset   [q] Quit\n")

# ─────────────────────────────────────────────────────────────
#  MAIN LOOP
# ─────────────────────────────────────────────────────────────
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h_frame, w_frame = frame.shape[:2]

    # ── 10. Face detection ────────────────────────────────────
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1,
        minNeighbors=5, minSize=(48, 48)
    )
    face_detected = len(faces) > 0

    for (x, y, w, h) in faces:
        # ── 11. Preprocess face ───────────────────────────────
        face_crop       = gray[y:y+h, x:x+w]
        face_resized    = cv2.resize(face_crop, (48, 48))
        face_normalized = face_resized / 255.0
        face_input      = face_normalized.reshape(1, 48, 48, 1)

        # ── 12. Predict emotion ───────────────────────────────
        prediction    = model.predict(face_input, verbose=0)
        emotion_index = np.argmax(prediction)
        emotion       = emotion_labels[emotion_index]
        confidence    = float(prediction[0][emotion_index])

        # ── 13. Rolling smoothing ─────────────────────────────
        emotion_buffer.append(emotion)
        dominant_emotion = Counter(emotion_buffer).most_common(1)[0][0]
        dominant_conf    = confidence

        # ── 14. Draw face bounding box ────────────────────────
        display_emotion = (
            final_fusion['final_emotion']
            if final_fusion else dominant_emotion
        )
        color = COLORS.get(display_emotion, (255, 255, 255))
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(
            frame,
            f"{display_emotion.upper()}  {confidence*100:.1f}%",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2
        )

    # ── 15. No face message ───────────────────────────────────
    if not face_detected:
        cv2.putText(frame,
                    "No face detected — please look at camera",
                    (w_frame//2 - 230, h_frame//2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 100, 255), 2)

    # ─────────────────────────────────────────────────────────
    #  PHASE SYSTEM
    # ─────────────────────────────────────────────────────────
    if face_detected:
        frame_count += 1

    # ── PHASE 1: Delay ────────────────────────────────────────
    if frame_count < DELAY_FRAMES:
        remaining = int((DELAY_FRAMES - frame_count) / FPS) + 1
        overlay   = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w_frame, 70), (20, 20, 40), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        cv2.putText(frame,
                    f"Getting ready... analysing in {remaining}s",
                    (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (200, 200, 0), 2)
        cv2.putText(frame,
                    "Please face the camera naturally",
                    (20, 58),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

    # ── PHASE 2: Voting ───────────────────────────────────────
    elif frame_count < TOTAL_FRAMES and not popup_shown:
        elapsed      = frame_count - DELAY_FRAMES
        seconds_done = int(elapsed / FPS)

        if frame_count - last_vote_frame >= FPS and face_detected:
            voting_pool.append(dominant_emotion)
            last_vote_frame = frame_count
            print(f"🗳️  Vote {len(voting_pool)}/7 → {dominant_emotion}")

        progress = elapsed / VOTING_FRAMES
        bar_full = w_frame - 40
        bar_done = int(bar_full * progress)

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w_frame, 80), (20, 20, 40), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        cv2.rectangle(frame, (20, 50), (20 + bar_full, 68), (50, 50, 50), -1)
        cv2.rectangle(frame, (20, 50), (20 + bar_done, 68), (0, 220, 120), -1)
        cv2.putText(frame,
                    f"Reading your mood... {seconds_done}/7s  "
                    f"(votes: {len(voting_pool)})",
                    (20, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 120), 2)

        if voting_pool:
            vote_counts = Counter(voting_pool)
            summary     = "  ".join(
                f"{e}:{c}" for e, c in vote_counts.most_common()
            )
            cv2.putText(frame, f"Votes: {summary}",
                        (20, h_frame - 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

    # ── PHASE 3: Majority + popup ─────────────────────────────
    elif frame_count >= TOTAL_FRAMES and not popup_shown:
        if voting_pool:
            vote_counts      = Counter(voting_pool)
            majority_emotion = vote_counts.most_common(1)[0][0]
            majority_count   = vote_counts.most_common(1)[0][1]
            majority_conf    = majority_count / len(voting_pool)

            print("\n🌳 Voting complete!")
            print(f"   Results: {dict(vote_counts)}")
            print(f"   ✅ Majority: {majority_emotion.upper()} "
                  f"({majority_count}/{len(voting_pool)} votes "
                  f"{majority_conf*100:.0f}%)")

            popup_shown = True
            show_chat_popup(majority_emotion, majority_conf, on_fusion_result)
        else:
            print("⚠️  No votes collected. Please face camera and reset.")
            reset_all()

    # ── PHASE 4: Final result + songs on screen ───────────────
    if final_fusion:
        emotion_color = COLORS.get(
            final_fusion['final_emotion'], (255, 255, 255)
        )

        # Bottom result banner
        overlay = frame.copy()
        cv2.rectangle(overlay,
                      (0, h_frame - 80), (w_frame, h_frame),
                      (20, 20, 40), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

        cv2.putText(frame,
                    f"FINAL: {final_fusion['final_emotion'].upper()}  "
                    f"({final_fusion['final_confidence']*100:.0f}% confident)",
                    (20, h_frame - 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, emotion_color, 2)

        source_labels = {
            'text-dominant': 'Chat refined the emotion',
            'face-dominant': 'Face was dominant signal',
            'both-agree':    'Face + Chat both agreed',
            'face-only':     'Chat was skipped',
        }
        cv2.putText(frame,
                    source_labels.get(final_fusion['source'], ''),
                    (20, h_frame - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

        cv2.putText(frame, "[r] Reset  [q] Quit",
                    (w_frame - 200, h_frame - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 100, 100), 1)

        # ── Song panel (right side) ───────────────────────────
        if current_songs:
            panel_h = 35 + 28 * len(current_songs)
            panel_x = w_frame - 355

            overlay = frame.copy()
            cv2.rectangle(overlay,
                          (panel_x, 85),
                          (w_frame - 5, 85 + panel_h),
                          (15, 15, 35), -1)
            cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)

            # Panel title
            cv2.putText(frame,
                        f"Songs for {final_fusion['final_emotion'].upper()}",
                        (panel_x + 8, 108),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 215, 255), 1)

            # Song list
            for i, song in enumerate(current_songs):
                name   = song['name'][:22]
                artist = song['artist'][:14]
                label  = f"{i+1}. {name} - {artist}"
                cv2.putText(frame, label,
                            (panel_x + 8, 133 + i * 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                            (220, 220, 220), 1)

    else:
        cv2.putText(frame, "[c] Chat  [r] Reset  [q] Quit",
                    (w_frame - 270, h_frame - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 100, 100), 1)

    # ── 16. Show frame ────────────────────────────────────────
    cv2.imshow('Emotion Music System', frame)

    # ── 17. Key controls ──────────────────────────────────────
    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break
    elif key == ord('r'):
        reset_all()
    elif key == ord('c') and not popup_shown:
        popup_shown = True
        show_chat_popup(dominant_emotion, dominant_conf, on_fusion_result)
        print(f"\n💬 Manual chat opened for: {dominant_emotion.upper()}")
    elif key == ord('n'):
        player.next_song()
        print("⏭️  Next song!")
    elif key == ord('s'):
        player.stop()
    elif key == ord('p'):
        player.pause()

    # ── 18. feedback_function ──────────────────────────────────────
    # Feedback handler is defined earlier; no duplicate needed here.
# ─────────────────────────────────────────────────────────────
#  SESSION END
# ─────────────────────────────────────────────────────────────
cap.release()
cv2.destroyAllWindows()

print("\n" + "="*45)
print("  SESSION ENDED")
print("="*45)
if final_fusion:
    print(f"  Final emotion : {final_fusion['final_emotion'].upper()}")
    print(f"  Confidence    : {final_fusion['final_confidence']*100:.0f}%")
    print(f"  Source        : {final_fusion['source']}")
    if voting_pool:
        print(f"  Voting log    : {dict(Counter(voting_pool))}")
    if current_songs:
        print("\n  🎵 Recommended songs:")
        for i, song in enumerate(current_songs, 1):
            print(f"  {i}. {song['name']} — {song['artist']}")
else:
    print("  No final emotion determined.")
print("="*45)
