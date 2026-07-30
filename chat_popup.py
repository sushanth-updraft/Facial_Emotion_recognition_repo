# chat_popup.py
import tkinter as tk
import threading
from emotion_chat_engine import EmotionEngine

analyzer = EmotionEngine()

EMOTION_QUESTIONS = {
    'happy':    "What's making you smile today? 😊",
    'sad':      "Want to share what's bothering you? 💙",
    'angry':    "What's frustrating you right now? 😤",
    'neutral':  "How are you really feeling today? 🤔",
    'surprise': "Something unexpected happen today? 😮",
    'fear':     "Feeling anxious about something? 😟",
    'disgust':  "Something bothering you today? 😕",
}


class ChatPopup:
    def __init__(self, face_emotion: str, face_confidence: float, on_result):
        self.face_emotion    = face_emotion
        self.face_confidence = face_confidence
        self.on_result       = on_result
        self.result          = None
        self._build_ui()

    def _build_ui(self):
        self.root = tk.Tk()
        self.root.title("🎵 How are you feeling?")
        self.root.geometry("500x300")
        self.root.resizable(False, False)
        self.root.configure(bg="#1a1a2e")
        self.root.attributes("-topmost", True)

        tk.Label(
            self.root,
            text=f"Face detected: {self.face_emotion.upper()}  "
                 f"({self.face_confidence*100:.0f}% confident)",
            font=("Helvetica", 10),
            fg="#8b949e", bg="#1a1a2e"
        ).pack(pady=(16, 4))

        question = EMOTION_QUESTIONS.get(
            self.face_emotion, "How are you feeling right now?"
        )
        tk.Label(
            self.root,
            text=question,
            font=("Helvetica", 14, "bold"),
            fg="#58a6ff", bg="#1a1a2e",
            wraplength=460
        ).pack(pady=(4, 16))

        tk.Label(
            self.root,
            text="Type how you feel:",
            font=("Helvetica", 10),
            fg="#a0a0c0", bg="#1a1a2e"
        ).pack()

        self.input_var = tk.StringVar()
        self.input_box = tk.Entry(
            self.root,
            textvariable=self.input_var,
            font=("Helvetica", 12),
            bg="#21262d", fg="#f0f6fc",
            insertbackground="white",
            relief="flat", bd=8,
            width=40
        )
        self.input_box.pack(pady=8, ipady=6)
        self.input_box.focus()
        self.input_box.bind("<Return>", self._on_submit)

        btn_frame = tk.Frame(self.root, bg="#1a1a2e")
        btn_frame.pack(pady=12)

        tk.Button(
            btn_frame,
            text="🎵 Find My Songs",
            font=("Helvetica", 11, "bold"),
            bg="#238636", fg="white",
            relief="flat", cursor="hand2",
            padx=16, pady=8,
            command=self._on_submit
        ).grid(row=0, column=0, padx=8)

        tk.Button(
            btn_frame,
            text="Skip →",
            font=("Helvetica", 10),
            bg="#333", fg="#aaa",
            relief="flat", cursor="hand2",
            padx=12, pady=8,
            command=self._on_skip
        ).grid(row=0, column=1, padx=8)

        self.root.protocol("WM_DELETE_WINDOW", self._on_skip)
        self.root.mainloop()

    def _on_submit(self, event=None):
        text = self.input_var.get().strip()
        if not text:
            return

        # Analyze using HuggingFace
        text_result     = analyzer.analyze_text(text)
        text_emotion    = text_result['emotion']
        text_confidence = text_result['confidence']

        # Fusion logic
        face_score = self.face_confidence * 0.4
        text_score = text_confidence * 0.6

        if text_score > face_score:
            final_emotion    = text_emotion
            final_confidence = text_score + (face_score * 0.3)
            source           = "text-dominant"
        elif text_emotion == self.face_emotion:
            final_emotion    = self.face_emotion
            final_confidence = face_score + text_score
            source           = "both-agree"
        else:
            final_emotion    = self.face_emotion
            final_confidence = face_score
            source           = "face-dominant"

        fusion = {
            'final_emotion':    final_emotion,
            'final_confidence': min(final_confidence, 1.0),
            'face_emotion':     self.face_emotion,
            'text_emotion':     text_emotion,
            'source':           source,
        }

        print(f"\n🧠 HuggingFace result: {text_emotion} ({text_confidence:.0%})")
        print(f"   Fusion: {final_emotion} ({source})")

        self.result = fusion
        self.root.destroy()

        if self.on_result:
            self.on_result(fusion)

    def _on_skip(self):
        self.root.destroy()
        if self.on_result:
            self.on_result({
                'final_emotion':    self.face_emotion,
                'final_confidence': self.face_confidence,
                'face_emotion':     self.face_emotion,
                'text_emotion':     None,
                'source':           'face-only',
            })


def show_chat_popup(face_emotion: str, face_confidence: float, on_result):
    t = threading.Thread(
        target=ChatPopup,
        args=(face_emotion, face_confidence, on_result),
        daemon=True
    )
    t.start()