# sentiment_analyzer.py
# Analyzes text input and returns emotion + sentiment score

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# ── Keyword mapping to emotions ───────────────────────────────
EMOTION_KEYWORDS = {
    'happy':    ['happy', 'excited', 'great', 'amazing', 'wonderful', 
                 'fantastic', 'joy', 'love', 'awesome', 'good', 'smile'],
    'sad':      ['sad', 'depressed', 'lonely', 'tired', 'upset', 
                 'unhappy', 'crying', 'miss', 'hurt', 'broken', 'lost'],
    'angry':    ['angry', 'frustrated', 'annoyed', 'mad', 'furious', 
                 'hate', 'irritated', 'rage', 'stress', 'fed up'],
    'fear':     ['scared', 'anxious', 'nervous', 'afraid', 'worried', 
                 'panic', 'stressed', 'uneasy', 'dread', 'terror'],
    'surprise': ['surprised', 'shocked', 'unexpected', 'wow', 'omg', 
                 'unbelievable', 'sudden', 'amazed', 'astonished'],
    'disgust':  ['disgusted', 'gross', 'awful', 'terrible', 'horrible', 
                 'nasty', 'sick', 'revolting', 'yuck', 'bad'],
    'neutral':  ['okay', 'fine', 'normal', 'alright', 'whatever', 
                 'nothing', 'just', 'regular', 'usual', 'meh'],
}

# ── Smart questions based on face emotion ─────────────────────
EMOTION_QUESTIONS = {
    'happy':    "What's making you smile today? 😊",
    'sad':      "Want to share what's bothering you? 💙",
    'angry':    "What's frustrating you right now? 😤",
    'neutral':  "How are you really feeling today? 🤔",
    'surprise': "Something unexpected happen today? 😮",
    'fear':     "Feeling anxious about something? 😟",
    'disgust':  "Something bothering you today? 😕",
}


class SentimentAnalyzer:
    def __init__(self):
        self.analyzer = SentimentIntensityAnalyzer()
        print("✅ Sentiment analyzer ready!")

    def get_question(self, face_emotion: str) -> str:
        """Returns smart question based on detected face emotion."""
        return EMOTION_QUESTIONS.get(face_emotion, "How are you feeling right now?")

    def analyze_text(self, text: str) -> dict:
        """
        Analyzes text and returns:
        - text_emotion: detected emotion from text
        - sentiment_score: -1 to +1
        - confidence: how sure we are
        """
        # ── VADER sentiment scores ────────────────────────────
        scores = self.analyzer.polarity_scores(text)
        compound = scores['compound']  # -1 (negative) to +1 (positive)

        # ── Keyword matching ──────────────────────────────────
        text_lower = text.lower()
        keyword_scores = {}

        for emotion, keywords in EMOTION_KEYWORDS.items():
            matches = sum(1 for word in keywords if word in text_lower)
            keyword_scores[emotion] = matches

        # ── Determine text emotion ────────────────────────────
        # First try keyword matching
        best_keyword_emotion = max(keyword_scores, key=keyword_scores.get)
        keyword_confidence = keyword_scores[best_keyword_emotion]

        if keyword_confidence > 0:
            text_emotion = best_keyword_emotion
        else:
            # Fall back to VADER compound score
            if compound >= 0.3:
                text_emotion = 'happy'
            elif compound <= -0.5:
                text_emotion = 'sad'
            elif compound <= -0.2:
                text_emotion = 'angry'
            else:
                text_emotion = 'neutral'

        return {
            'text_emotion':  text_emotion,
            'compound':      compound,
            'confidence':    min(keyword_confidence / 3, 1.0),
            'positive':      scores['pos'],
            'negative':      scores['neg'],
            'neutral_score': scores['neu'],
        }

    def fuse_emotions(self, face_emotion: str, face_confidence: float,
                      text_result: dict) -> dict:
        """
        Fuses face emotion + text sentiment into final emotion.
        
        Formula:
        Final = (face × 0.4) + (text × 0.6)
        Text gets higher weight because what you SAY
        is more honest than what your face shows.
        """
        FACE_WEIGHT = 0.4
        TEXT_WEIGHT = 0.6

        text_emotion = text_result['text_emotion']
        text_confidence = text_result['confidence']

        # ── Calculate weighted scores ─────────────────────────
        face_score = face_confidence * FACE_WEIGHT
        text_score = text_confidence * TEXT_WEIGHT if text_confidence > 0 else 0

        # ── Decision logic ────────────────────────────────────
        if text_score > face_score:
            final_emotion = text_emotion
            final_confidence = text_score + (face_score * 0.3)
            source = "text-dominant"
        elif text_emotion == face_emotion:
            # Both agree → high confidence
            final_emotion = face_emotion
            final_confidence = face_score + text_score
            source = "both-agree"
        else:
            # Face dominates when text is unclear
            final_emotion = face_emotion
            final_confidence = face_score
            source = "face-dominant"

        print(f"\n🧠 Fusion Result:")
        print(f"   Face: {face_emotion} ({face_confidence:.0%}) × 0.4")
        print(f"   Text: {text_emotion} ({text_confidence:.0%}) × 0.6")
        print(f"   Final: {final_emotion} ({min(final_confidence, 1.0):.0%})")
        print(f"   Source: {source}")

        return {
            'final_emotion':    final_emotion,
            'final_confidence': min(final_confidence, 1.0),
            'face_emotion':     face_emotion,
            'text_emotion':     text_emotion,
            'source':           source,
        }