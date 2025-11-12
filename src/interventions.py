# src/interventions.py

from plyer import notification
import random
import os
import threading


# Use a library that can play sound in the background without blocking
# Ensure you have installed it: pip install playsound==1.2.2
try:
    from playsound import playsound
except ImportError:
    print("Warning: 'playsound' library not found. Audio interventions will not work.")
    def playsound(path): pass # Define a dummy function to prevent crashes

# --- Helper to dynamically find the assets folder path ---
# This makes the path relative to the current file, so it works from anywhere
ASSETS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'assets')


def _send_notification(title, message):
    """A helper function to send a cross-platform desktop notification."""
    try:
        notification.notify(
            title=title,
            message=message,
            app_name="Cognitive Focus",
            timeout=10  # Notification will disappear after 10 seconds
        )
    except Exception as e:
        print(f"Error sending notification: {e}")

# --- Library of Specific Intervention Functions ---

def show_breathing_exercise():
    """Sends a notification for a guided breathing exercise."""
    _send_notification(
        title="💡 Mindful Moment: Box Breathing",
        message="Let's reset. Breathe in (4s), hold (4s), out (4s), hold (4s)."
    )

def show_motivational_prompt():
    """Sends a notification with a random motivational quote."""
    prompts = [
        "One task at a time is all it takes. You can do this!",
        "Is what you're doing right now helping you reach your goal?",
        "Take a deep breath and refocus on your primary task.",
        "Progress, not perfection. Keep going!",
    ]
    _send_notification(
        title="🚀 Quick Boost",
        message=random.choice(prompts)
    )

def show_cognitive_reset_puzzle_prompt():
    """Sends a notification prompting the user to solve a puzzle in the app."""
    # This just notifies; the puzzle itself is handled in main_app.py
    _send_notification(
        title="🧠 Cognitive Reset",
        message="A puzzle is ready for you in the app to help you refocus."
    )

def show_eye_strain_tip():
    """Sends a notification with the 20-20-20 rule for eye care."""
    _send_notification(
        title="👀 Eye Care: Feeling Tired?",
        message="Try the 20-20-20 rule: Look at something 20 feet away for 20 seconds."
    )

def show_stretch_reminder():
    """Sends a notification reminding the user to take a physical break."""
    _send_notification(
        title="🤸 Quick Break",
        message="Time for a quick stretch! Stand up, roll your shoulders, and reach for the sky."
    )

def play_ambient_sound(sound_file_name='music.mp3'):
    """Plays a calming ambient sound in a separate thread to avoid blocking."""
    sound_file_path = os.path.join(ASSETS_PATH, sound_file_name)
    
    if os.path.exists(sound_file_path):
        # Run in a daemon thread so it doesn't prevent the app from closing
        threading.Thread(target=playsound, args=(sound_file_path,), daemon=True).start()
        _send_notification(
            title="🎧 Ambient Sound",
            message="Playing some calming sounds to help you focus."
        )
    else:
        print(f"Audio file not found: {sound_file_path}")
        _send_notification(
            title="Audio Error",
            message=f"Could not find the sound file: {sound_file_name}"
        )

# --- High-Level Intervention Callers (Used by MonitoringEngine) ---

def show_distraction_intervention(level=1):
    """
    Selects and triggers an appropriate distraction intervention.
    Higher levels could be more direct.
    """
    if level == 1:
        # Initial, gentle interventions
        options = [show_motivational_prompt, show_cognitive_reset_puzzle_prompt]
    else:
        # Escalated, more direct interventions
        options = [show_breathing_exercise, play_ambient_sound]
        
    random.choice(options)()

def show_fatigue_intervention():
    """Selects and triggers a notification specifically for fatigue."""
    options = [show_eye_strain_tip, show_stretch_reminder, play_ambient_sound]
    random.choice(options)()

def notify_puzzle_available():
    """Sends a notification to alert the user that a puzzle is ready in the app."""
    _send_notification(
        title="🧠 Puzzle Ready!",
        message="A cognitive reset puzzle is available for you in the dashboard."
    )