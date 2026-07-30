from transformers import pipeline

class EmotionEngine:
    def __init__(self):
        """
        Initializes the michelleli99 emotion classifier model.
        Natively covers: anger, disgust, fear, joy (happy), neutral, sadness, surprise
        """
        print("Loading michelleli99/emotion_text_classifier engine...")
        
        # This loads your chosen model directly into your local machine
        self.classifier = pipeline(
            "text-classification", 
            model="michelleli99/emotion_text_classifier"
        )
        print("Backend Emotion Engine is live!")

    def analyze_text(self, text: str) -> dict:
        """
        Processes text and extracts clean, standardized emotions for your project.
        """
        if not text.strip():
            return {"emotion": "neutral", "confidence": 1.0}
            
        # Run inference locally
        raw_output = self.classifier(text)
        dominant = raw_output[0] # Extract the highest-scoring emotion dict
        
        # Standardize 'joy' to 'happy' to match your exact structural list
        label_mapping = {
            'joy': 'happy',
            'sadness': 'sad',
            'anger': 'angry'
        }
        
        raw_label = dominant['label'].lower()
        clean_label = label_mapping.get(raw_label, raw_label)
        
        return {
            "emotion": clean_label,
            "confidence": round(dominant['score'], 4)
        }

# --- Independent Backend Test ---
if __name__ == "__main__":
    engine = EmotionEngine()
    
    # Quick test to prove the 7-emotion array works locally
    sample_text = "I can't believe I passed that exam, it completely caught me off guard!"
    result = engine.analyze_text(sample_text)
    
    print("\n[Diagnostic Test Result]")
    print(f"Input Text : {sample_text}")
    print(f"Processed  : {result}")
