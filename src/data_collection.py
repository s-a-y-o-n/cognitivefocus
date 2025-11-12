# src/data_collection.py

import csv
import time
from datetime import datetime
import pygetwindow as gw
from multiprocessing import Process, Queue
from behavioral_tracker import BehavioralTracker
from gaze_tracker import GazeTracker

# --- Config ---
LOG_FILE = 'data/behavioral_log.csv'
LOOP_SLEEP_TIME = 0.1

# --- CSV Logging ---
CSV_HEADER = ['timestamp', 'event_type', 'details']
# We start with a clean log file each time the script is run
with open(LOG_FILE, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(CSV_HEADER)

def log_event(event_type, details):
    timestamp = datetime.now().isoformat()
    with open(LOG_FILE, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([timestamp, event_type, str(details)])
    # Optional: print for real-time feedback, can be noisy
    # print(f"Logged: {event_type} - {details}")

# --- Gaze Tracker Process Function ---
def run_gaze_tracker(data_queue):
    tracker = GazeTracker()
    tracker.run(data_queue)

# --- Main Monitoring Loop ---
def start_monitoring():
    print("Starting full data collection... Press Ctrl+C to stop.")
    
    # --- Setup Multiprocessing for Gaze Tracker ---
    gaze_queue = Queue()
    gaze_process = Process(target=run_gaze_tracker, args=(gaze_queue,))
    gaze_process.start()

    # --- Setup Behavioral Tracker (Keyboard/Mouse) ---
    behavioral_tracker = BehavioralTracker(log_callback=log_event)
    behavioral_tracker.start()

    last_window_title = None
    last_gaze_direction = None

    try:
        while True:
            # --- Log Active Window ---
            active_window = gw.getActiveWindow()
            current_window_title = active_window.title if active_window else "No Active Window"
            if current_window_title != last_window_title:
                log_event('window_change', current_window_title)
                last_window_title = current_window_title
            
            # --- Log Detailed Eye Data from Gaze Tracker ---
            # Drain the queue to get the most recent data
            latest_eye_data = None
            while not gaze_queue.empty():
                latest_eye_data = gaze_queue.get()

            if latest_eye_data:
                # Log gaze direction if it has changed
                gaze_direction = latest_eye_data.get('gaze_direction')
                if gaze_direction and gaze_direction != last_gaze_direction:
                    log_event('gaze_direction', gaze_direction)
                    last_gaze_direction = gaze_direction
                
                # Log if a blink was detected in this frame
                if latest_eye_data.get('is_blinking'):
                    log_event('blink', 'True')
                
                # Optionally, log the raw EAR value
                # log_event('ear_value', f"{latest_eye_data.get('ear'):.4f}")

            time.sleep(LOOP_SLEEP_TIME)

    except KeyboardInterrupt:
        print("\nStopping all processes...")
    finally:
        behavioral_tracker.stop()
        gaze_process.terminate()
        gaze_process.join()
        print("Monitoring stopped. Final log file at:", LOG_FILE)

if __name__ == "__main__":
    start_monitoring()