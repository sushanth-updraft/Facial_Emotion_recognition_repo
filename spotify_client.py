# spotify_client.py
import requests

# ── Emotion → Search Terms ────────────────────────────────────
EMOTION_SEARCH_MAP = {
    "happy":    "happy feel good upbeat",
    "sad":      "sad heartbreak emotional",
    "angry":    "angry rock intense",
    "neutral":  "chill relaxing indie",
    "surprise": "energetic party exciting",
    "fear":     "calm peaceful ambient",
    "disgust":  "punk alternative grunge",
}


class SpotifyClient:
    ITUNES_URL = "https://itunes.apple.com/search"

    def __init__(self):
        print("✅ Music client initialized!")

    def get_recommendations(self, emotion: str, limit: int = 5) -> list:
        query = EMOTION_SEARCH_MAP.get(emotion.lower(), "music")

        try:
            response = requests.get(
                self.ITUNES_URL,
                params={
                    "term":    query,
                    "media":   "music",
                    "entity":  "song",
                    "limit":   limit * 2,
                    "country": "IN",
                },
                timeout=10,
            )
            response.raise_for_status()
            results = response.json().get("results", [])

            songs = []
            for track in results:
                if track.get("trackName") and track.get("artistName"):
                    songs.append({
                        "name":        track["trackName"],
                        "artist":      track["artistName"],
                        "url":         track.get("trackViewUrl", ""),
                        "preview_url": track.get("previewUrl", ""),
                        "album":       track.get("collectionName", ""),
                    })
                if len(songs) >= limit:
                    break
            return songs

        except Exception as e:
            print(f"❌ Music API error: {e}")
            return []