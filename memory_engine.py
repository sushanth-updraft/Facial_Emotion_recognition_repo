import pandas as pd
from datetime import datetime, timedelta
import os

class MemoryEngine:
    def __init__(self, filename="emotion_history.csv"):
        self.filename = filename

    def log_session(self, emotion: str):
        """Logs the current date, time, and detected emotion into a CSV file."""
        now = datetime.now()
        new_entry = pd.DataFrame([{
            "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
            "emotion": emotion
        }])
        
        if os.path.exists(self.filename):
            df = pd.read_csv(self.filename)
            df = pd.concat([df, new_entry], ignore_index=True)
        else:
            df = new_entry
            
        df.to_csv(self.filename, index=False)
        print(f"[Memory Engine] Logged '{emotion}' at {now.strftime('%H:%M')}")

    def check_stress_pattern(self) -> bool:
        """
        Feature 4 Core Logic: Checks if the user has logged a stress emotion 
        (sad, angry, fear) around this hour over the last 3 days.
        """
        if not os.path.exists(self.filename):
            return False
            
        df = pd.read_csv(self.filename)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # Calculate time windows
        current_time = datetime.now()
        three_days_ago = current_time - timedelta(days=3)
        current_hour = current_time.hour
        
        # Filter for data from the past 3 days
        recent_df = df[df['timestamp'] >= three_days_ago]
        
        # Filter for entries within a +/- 1 hour window of the current hour
        target_hours = [current_hour - 1, current_hour, current_hour + 1]
        hourly_df = recent_df[recent_df['timestamp'].dt.hour.isin(target_hours)]
        
        # Count negative/stress states
        stress_emotions = ['angry', 'sad', 'fear']
        stress_count = hourly_df['emotion'].isin(stress_emotions).sum()
        
        # If logged 3 or more times, trigger intervention mode
        return stress_count >= 3

# --- QUICK BACKEND TEST ---
if __name__ == "__main__":
    memory = MemoryEngine("test_history.csv")
    
    # Simulate historical stress entries to test the logic loop
    print("Simulating 3 days of evening stress...")
    memory.log_session("angry")
    memory.log_session("sad")
    memory.log_session("fear")
    
    # Check if the engine flags it
    if memory.check_stress_pattern():
        print("\n🔥 SUCCESS: Pattern detected! Proactive intervention works.")
    else:
        print("\n❌ Pattern not detected. Check time variables.")
        
    # Clean up test file
    if os.path.exists("test_history.csv"):
        os.remove("test_history.csv")
