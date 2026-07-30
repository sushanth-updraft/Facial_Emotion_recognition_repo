# feedback_popup.py
import tkinter as tk
import json
import os
import threading
from datetime import datetime

FEEDBACK_FILE = "data/feedback_weights.json"
LEARNING_RATE = 0.1
DECAY         = 0.99
DEFAULT_W     = 1.0
MIN_W         = 0.1
MAX_W         = 3.0


class FeedbackEngine:
    def __init__(self):
        os.makedirs("data", exist_ok=True)
        self.weights = self._load()
        print("✅ Feedback engine initialized!")

    def _load(self) -> dict:
        if os.path.exists(FEEDBACK_FILE):
            with open(FEEDBACK_FILE) as f:
                return json.load(f)
        return {}

    def _save(self):
        with open(FEEDBACK_FILE, "w") as f:
            json.dump(self.weights, f, indent=2)

    def get_weight(self, emotion: str) -> float:
        return self.weights.get(emotion, DEFAULT_W)

    def update(self, emotion: str, accepted: bool):
        reward = +1.0 if accepted else -1.0
        w      = self.weights.get(emotion, DEFAULT_W)
        w      = w * DECAY + LEARNING_RATE * reward
        w      = max(MIN_W, min(MAX_W, w))
        self.weights[emotion] = round(w, 4)
        self._save()
        action = "✅ Reward" if accepted else "❌ Penalty"
        print(f"{action} for '{emotion}' → weight: {w:.3f}")


class FeedbackPopup:
    def __init__(self, emotion: str, song: str, callback):
        self.emotion  = emotion
        self.callback = callback
        self._build(song)

    def _build(self, song: str):
        self.root = tk.Tk()
        self.root.title("How was that? 🎵")
        self.root.geometry("420x250")
        self.root.resizable(False, False)
        self.root.configure(bg="#1a1a2e")
        self.root.attributes("-topmost", True)

        tk.Label(
            self.root,
            text=f"Emotion detected: {self.emotion.upper()}",
            font=("Helvetica", 13, "bold"),
            fg="#e94560", bg="#1a1a2e"
        ).pack(pady=(20, 4))

        tk.Label(
            self.root,
            text=f"Now playing: {song}",
            font=("Helvetica", 10),
            fg="#8b949e", bg="#1a1a2e"
        ).pack(pady=(0, 4))

        tk.Label(
            self.root,
            text="Did this match your mood?",
            font=("Helvetica", 12, "bold"),
            fg="#e0e0e0", bg="#1a1a2e"
        ).pack(pady=(16, 12))

        btn_frame = tk.Frame(self.root, bg="#1a1a2e")
        btn_frame.pack()

        tk.Button(
            btn_frame,
            text="👍  Yes, perfect!",
            font=("Helvetica", 11, "bold"),
            bg="#0f9b58", fg="white",
            width=14, height=2,
            relief="flat", cursor="hand2",
            command=lambda: self._respond(True)
        ).grid(row=0, column=0, padx=8)

        tk.Button(
            btn_frame,
            text="👎  Not really",
            font=("Helvetica", 11, "bold"),
            bg="#c0392b", fg="white",
            width=14, height=2,
            relief="flat", cursor="hand2",
            command=lambda: self._respond(False)
        ).grid(row=0, column=1, padx=8)

        self.root.protocol("WM_DELETE_WINDOW",
                           lambda: self._respond(None))
        self.root.mainloop()

    def _respond(self, accepted):
        self.root.destroy()
        if accepted is not None and self.callback:
            self.callback(self.emotion, accepted)


def show_feedback_popup(emotion: str, song: str, callback):
    threading.Thread(
        target=FeedbackPopup,
        args=(emotion, song, callback),
        daemon=True
    ).start()