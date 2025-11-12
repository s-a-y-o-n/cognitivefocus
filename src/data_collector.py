# src/data_collector.py

import pandas as pd
import os
import sys
from multiprocessing import Process, Queue
from pynput import keyboard
import time
from datetime import datetime

# --- Ensure other modules can be imported ---
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

from src.gaze_tracker import GazeTracker
from src.behavioral_tracker import BehavioralTracker

# --- Global variables for the listener ---
current_label = 1  # Start with 'focused' (1) by default
is_running = True

def on_press(key):
    """Reacts to key presses to change the current label."""
    global current_label, is_running
    try:
        if key.char == 'f':
            current_label = 1
            print("\n--- Switched to FOCUSED (1) ---\n")
        elif key.char == 'a':
            current_label = -1
            print("\n--- Switched to ANOMALY (-1) ---\n")
    except AttributeError:
        if key == keyboard.Key.esc:
            print("\n--- Stopping data collection... ---")
            is_running = False
            return False  # Stop the listener

def run_gaze_tracker(data_queue):
    """Target function to run the GazeTracker."""
    try:
        GazeTracker(data_queue).run()
    except Exception as e:
        print(f"Gaze Tracker process error: {e}")

def run_behavioral_tracker(log_queue):
    """Target function to run the BehavioralTracker."""
    try:
        tracker = BehavioralTracker(lambda data: log_queue.put(data))
        tracker.start()
        while is_running:
            time.sleep(0.5)
        tracker.stop()
    except Exception as e:
        print(f"Behavioral Tracker process error: {e}")

def collect_labeled_data(username):
    """
    Main function to run trackers and collect data with real-time labels.
    """
    global is_running
    is_running = True
    
    gaze_queue = Queue()
    behavioral_queue = Queue()

    # Start the key listener in the main process
    listener = keyboard.Listener(on_press=on_press)
    listener.start()

    print("--- Starting Data Collection ---")
    print("Press 'f' to label as FOCUSED (1)")
    print("Press 'a' to label as ANOMALY (-1)")
    print("Press 'Esc' to stop and save.")

    # Start the trackers in separate processes
    gaze_process = Process(target=run_gaze_tracker, args=(gaze_queue,), daemon=True)
    behavioral_process = Process(target=run_behavioral_tracker, args=(behavioral_queue,), daemon=True)
    gaze_process.start()
    behavioral_process.start()

    collected_data = []

    try:
        while is_running:
            while not gaze_queue.empty():
                event = gaze_queue.get()
                event['ground_truth'] = current_label
                collected_data.append(event)

            while not behavioral_queue.empty():
                event = behavioral_queue.get()
                event['ground_truth'] = current_label
                collected_data.append(event)
            
            # Print a live status without spamming the console
            print(f"\rCollecting data... Current Label: {'FOCUSED' if current_label == 1 else 'ANOMALY'} | Records: {len(collected_data)}", end="")
            time.sleep(0.1)

    except KeyboardInterrupt:
        is_running = False
    finally:
        # --- Cleanup and Save ---
        if listener.is_alive():
            listener.stop()
        
        # Terminate processes if they are still running
        if gaze_process.is_alive(): gaze_process.terminate()
        if behavioral_process.is_alive(): behavioral_process.terminate()
        gaze_process.join(timeout=2)
        behavioral_process.join(timeout=2)

        if collected_data:
            df = pd.DataFrame(collected_data)
            df.sort_values(by='timestamp', inplace=True)
            
            DATA_FOLDER = os.path.join(PROJECT_ROOT, 'data')
            os.makedirs(DATA_FOLDER, exist_ok=True)
            output_file = os.path.join(DATA_FOLDER, f'test_data_{username}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv')
            
            df.to_csv(output_file, index=False)
            print(f"\n\nData saved successfully to: {output_file}")
        else:
            print("\n\nNo data collected.")

if __name__ == '__main__':
    username = input("Enter a username for this data collection session: ")
    if username:
        collect_labeled_data(username)
    else:
        print("Username cannot be empty.")