# music_player.py
import pygame
import os
import random
import threading

MUSIC_FOLDER = "music_folder"
SUPPORTED = ('.mp3', '.wav', '.ogg', '.m4a')


class MusicPlayer:
    def __init__(self):
        pygame.mixer.init()
        self.current_song    = None
        self.current_emotion = None
        self.is_playing      = False
        print("✅ Music player initialized!")

    def get_songs(self, emotion: str) -> list:
        folder = os.path.join(MUSIC_FOLDER, emotion.lower())
        if not os.path.exists(folder):
            print(f"⚠️  Folder not found: {folder}")
            return []
        songs = [
            os.path.join(folder, f)
            for f in os.listdir(folder)
            if f.lower().endswith(SUPPORTED)
        ]
        return songs

    def play(self, emotion: str):
        songs = self.get_songs(emotion)
        if not songs:
            print(f"❌ No songs found for: {emotion}")
            return
        if len(songs) > 1 and self.current_song in songs:
            songs.remove(self.current_song)
        song = random.choice(songs)
        self.current_song    = song
        self.current_emotion = emotion
        threading.Thread(
            target=self._play_song,
            args=(song,),
            daemon=True
        ).start()

    def _play_song(self, song_path: str):
        try:
            pygame.mixer.music.load(song_path)
            pygame.mixer.music.play()
            self.is_playing = True
            song_name = os.path.basename(song_path)
            print(f"\n🎵 Now playing: {song_name}")
            print(f"   [n] Next song  [s] Stop  [p] Pause")
        except Exception as e:
            print(f"❌ Playback error: {e}")

    def next_song(self, emotion: str = None):
        self.stop()
        target = emotion or self.current_emotion
        if target:
            self.play(target)

    def stop(self):
        pygame.mixer.music.stop()
        self.is_playing = False
        print("⏹️  Music stopped.")

    def pause(self):
        if pygame.mixer.music.get_busy():
            pygame.mixer.music.pause()
            print("⏸️  Paused.")
        else:
            pygame.mixer.music.unpause()
            print("▶️  Resumed.")

    def is_song_playing(self) -> bool:
        return pygame.mixer.music.get_busy()