# src/monitoring_engine.py

import json
import random
import time
import pandas as pd
import numpy as np
import os
import sys
from multiprocessing import Process, Queue
from collections import deque
import joblib
from datetime import datetime
import traceback

# Ensure src modules can be imported
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

from src.gaze_tracker import GazeTracker, EAR_THRESHOLD
from src.behavioral_tracker import BehavioralTracker
from src.feedback_logger import log_outcome

# --- Process Target Functions for stable execution ---
def run_gaze_tracker(data_queue):
    try:
        GazeTracker(data_queue).run()
    except Exception as e:
        print(f"[GAZE_PROCESS] CRASHED: {e}\n{traceback.format_exc()}")

def run_behavioral_tracker(log_queue):
    try:
        BehavioralTracker(lambda data: log_queue.put(data)).start()
        while True: time.sleep(1)
    except Exception as e:
        print(f"[BEHAVIORAL_PROCESS] CRASHED: {e}\n{traceback.format_exc()}")

class MonitoringEngine:
    def __init__(self, username, alert_queue):
        self.username = username
        self.alert_queue = alert_queue
        self.is_running = False

        profiles_folder = os.path.join(PROJECT_ROOT, 'profiles')
        models_folder = os.path.join(PROJECT_ROOT, 'models')

        with open(os.path.join(profiles_folder, f'profile_{username}.json'), 'r') as f:
            self.profile = json.load(f)
        with open(os.path.join(profiles_folder, 'app_categories.json'), 'r') as f:
            self.app_categories = json.load(f)

        self.models = {}
        for file_name in os.listdir(models_folder):
            if file_name.startswith(f'model_') and file_name.endswith(f'_{username}.joblib'):
                activity = file_name.split('_')[1].upper()
                self.models[activity] = joblib.load(os.path.join(models_folder, file_name))
        
        if not self.models:
            raise FileNotFoundError("No trained models found for this user.")
        print(f"Loaded models for activities: {list(self.models.keys())}")

        self.TIME_WINDOW_SECONDS = 10
        self.PERCLOS_WINDOW_SECONDS = 3
        self.PERCLOS_THRESHOLD = 0.40

        self.data_buffer = deque()
        self.ear_buffer = deque()
        self.current_activity = "READING"
        self.state = "MONITORING"
        
        self.distraction_buffer = deque(maxlen=2)
        self.INTERVENTION_COOLDOWN_SECONDS = 20
        self.EVALUATION_SECONDS = 30
        self.last_intervention_time = 0
        self.evaluation_end_time = 0
        self.last_intervention = None

        # --- NEW: List of interventions and escalation tracker ---
        self.distraction_interventions = ["cognitive_puzzle", "breathing_exercise"]
        self.fatigue_interventions = ["stretch_reminder", "breathing_exercise", "play_ambient_sound"]
        self.interventions = ["cognitive_puzzle", "breathing_exercise", "stretch_reminder", "play_ambient_sound"]
        self.intervention_level = 0
        self.MAX_INTERVENTION_LEVEL = 3

        self.gaze_queue, self.behavioral_queue = Queue(), Queue()
        self.gaze_process = Process(target=run_gaze_tracker, args=(self.gaze_queue,), daemon=True)
        self.behavioral_process = Process(target=run_behavioral_tracker, args=(self.behavioral_queue,), daemon=True)

        # --- NEW: Load intervention effectiveness from logs ---
        self.intervention_effectiveness = self._load_intervention_effectiveness()
        print(f"Loaded intervention effectiveness: {self.intervention_effectiveness}")

    def _get_activity_from_title(self, window_title):
        for activity, keywords in self.app_categories.items():
            if any(keyword.lower() in window_title.lower() for keyword in keywords):
                return activity
        return "READING"

    def _engineer_features(self):
        if not self.data_buffer:
            return None
        df = pd.DataFrame(list(self.data_buffer))
        features = {}

        # --- THIS SECTION IS NOW ROBUST ---
        features['keystroke_rate'] = df['event_type'].eq('key_press').sum() / self.TIME_WINDOW_SECONDS if 'event_type' in df.columns else 0
        features['mouse_speed'] = pd.to_numeric(df.loc[df['event_type'] == 'mouse_speed_px_s', 'details'], errors='coerce').mean() if 'event_type' in df.columns else 0
        features['blink_count'] = df['is_blinking'].eq(True).sum() if 'is_blinking' in df.columns else 0
        features['gaze_shifts'] = df['gaze_direction'].nunique() if 'gaze_direction' in df.columns else 0
        features['window_switches'] = df['event_type'].eq('window_change').sum() if 'event_type' in df.columns else 0
        
        features['mouse_speed'] = features['mouse_speed'] if not np.isnan(features['mouse_speed']) else 0
        return pd.DataFrame([features])

    def run(self):
        self.is_running = True
        self.gaze_process.start(); self.behavioral_process.start()
        last_prediction_time = time.time()
        latest_gaze, latest_window = "Initializing", "Initializing"

        while self.is_running:
            try:
                # --- Data Collection and Buffer Pruning ---
                while not self.gaze_queue.empty():
                    event = self.gaze_queue.get()
                    self.data_buffer.append(event)
                    if 'ear' in event and event['ear'] is not None: self.ear_buffer.append(event)
                    if 'gaze_direction' in event: latest_gaze = event.get('gaze_direction')
                
                while not self.behavioral_queue.empty():
                    event = self.behavioral_queue.get()
                    self.data_buffer.append(event)
                    if event.get('event_type') == 'window_change':
                        latest_window = event.get('details', 'Unknown')
                        new_activity = self._get_activity_from_title(latest_window)
                        if new_activity != self.current_activity:
                            self.current_activity = new_activity
    
                now = datetime.now()
                while self.data_buffer and (now - datetime.fromisoformat(self.data_buffer[0]['timestamp'])).total_seconds() > self.TIME_WINDOW_SECONDS:
                    self.data_buffer.popleft()
                while self.ear_buffer and (now - datetime.fromisoformat(self.ear_buffer[0]['timestamp'])).total_seconds() > self.PERCLOS_WINDOW_SECONDS:
                    self.ear_buffer.popleft()
    
                # --- Live Metrics for UI ---
                live_metrics = {'perclos': 0.0, 'blink_rate_bpm': 0.0, 'keystroke_rate': 0.0}
                if self.data_buffer:
                    df = pd.DataFrame(list(self.data_buffer))
                    # --- THIS SECTION IS NOW ROBUST ---
                    if 'event_type' in df.columns:
                        live_metrics['keystroke_rate'] = df['event_type'].eq('key_press').sum() / self.TIME_WINDOW_SECONDS
                    if 'is_blinking' in df.columns:
                        live_metrics['blink_rate_bpm'] = (df['is_blinking'].eq(True).sum() / self.TIME_WINDOW_SECONDS) * 60
                
                if len(self.ear_buffer) > 10:
                    live_metrics['perclos'] = sum(1 for e in self.ear_buffer if e.get('ear', 1.0) < EAR_THRESHOLD) / len(self.ear_buffer)
    
                # --- State Machine Logic ---
                current_time = time.time()
    
                if self.state == "MONITORING":
                    if current_time - last_prediction_time > 3:
                        last_prediction_time = current_time
                        status, prediction_result = "FOCUSED", 1
    
                        if live_metrics['perclos'] > self.PERCLOS_THRESHOLD:
                            status = "FATIGUE"
                        else:
                            features = self._engineer_features()
                            model = self.models.get(self.current_activity)
                            if features is not None and model:
                                prediction_result = model.predict(features)[0]
                                if prediction_result == -1: status = "ANOMALY"
                        
                        self.distraction_buffer.append(prediction_result)
                        
                        is_sustained_distraction = all(p == -1 for p in self.distraction_buffer) and len(self.distraction_buffer) == self.distraction_buffer.maxlen
                        is_cooldown_over = current_time - self.last_intervention_time > self.INTERVENTION_COOLDOWN_SECONDS
                        
                        packet = {
                            'status': status, 'activity': self.current_activity, 'gaze_direction': latest_gaze,
                            'active_window': latest_window, 'live_metrics': live_metrics
                        }
                        trigger_intervention = (status == "FATIGUE" or is_sustained_distraction) and is_cooldown_over
                        if trigger_intervention:
                            self.last_intervention_time = current_time
                            self.intervention_level = 1
                            
                            if status == "FATIGUE":
                                self.last_intervention = random.choice(self.fatigue_interventions)
                                print(f"Fatigue detected. Triggering intervention: {self.last_intervention}")
                            else: # Sustained Distraction
                                interventions = self.distraction_interventions
                                weights = [self.intervention_effectiveness.get(i, 0.5) + 0.1 for i in interventions]
                                self.last_intervention = random.choices(interventions, weights=weights, k=1)[0]
                                print(f"Sustained distraction. Triggering weighted choice: {self.last_intervention}")

                            packet['intervention'] = self.last_intervention
                            self.state = "EVALUATING"
                            self.evaluation_end_time = current_time + self.EVALUATION_SECONDS
                            self.data_buffer.clear()
                        
                        self.alert_queue.put(packet)
    
                elif self.state == "EVALUATING":
                    if current_time > self.evaluation_end_time:
                        print("Silent evaluation complete. Assessing outcome...")
                        outcome = "FAILURE"
                        features = self._engineer_features()
                        model = self.models.get(self.current_activity)
                        if features is not None and model and model.predict(features)[0] == 1:
                            outcome = "SUCCESS"
                        
                        log_outcome(self.username, PROJECT_ROOT, self.last_intervention, outcome)
                        # --- NEW: Escalation Logic ---
                        if outcome == "SUCCESS":
                            print("Intervention successful. Returning to monitoring.")
                            self.state = "MONITORING"
                            self.distraction_buffer.clear()
                        else: # FAILURE
                            self.intervention_level += 1
                            if self.intervention_level > self.MAX_INTERVENTION_LEVEL:
                                print("Max intervention level reached. Returning to monitoring.")
                                self.state = "MONITORING"
                                self.distraction_buffer.clear()
                            else:
                                print(f"Intervention failed. Escalating to Level {self.intervention_level}.")
                                # Trigger a new, random intervention
                                self.last_intervention = random.choice(self.interventions)
                                new_packet = {
                                    'status': 'ANOMALY', 'intervention': self.last_intervention,
                                    'live_metrics': live_metrics, 'activity': self.current_activity,
                                    'gaze_direction': latest_gaze, 'active_window': latest_window
                                }
                                self.alert_queue.put(new_packet)
                                
                                # Reset the evaluation timer for another cycle
                                self.evaluation_end_time = current_time + self.EVALUATION_SECONDS
                                self.data_buffer.clear()
                        
                        self.data_buffer.clear(); self.ear_buffer.clear()
    
                time.sleep(0.1)
            except Exception as e:
                print(f"[MONITORING_ENGINE] An error occurred in the main loop: {e}\n{traceback.format_exc()}")
                time.sleep(1) # Prevent rapid-fire crashes

    
    def _load_intervention_effectiveness(self):
        """
        Loads feedback data and calculates the success rate for each intervention.
        Returns a dictionary of intervention -> success_rate.
        """
        feedback_file = os.path.join(PROJECT_ROOT, 'data', f"feedback_{self.username}.csv")
        
        # Start with a default effectiveness for all available interventions
        effectiveness = {intervention: 0.5 for intervention in self.interventions}

        if not os.path.exists(feedback_file):
            return effectiveness # Return default if no feedback exists yet

        df = pd.read_csv(feedback_file)
        if df.empty:
            return effectiveness

        # Calculate success rate: (number of successes) / (total attempts)
        for name, group in df.groupby('intervention'):
            successes = group['outcome'].eq('SUCCESS').sum()
            total = len(group)
            if total > 0:
                effectiveness[name] = successes / total
        
        return effectiveness

    
    def stop(self):
        self.is_running = False
        try:
            if self.gaze_process.is_alive(): self.gaze_process.terminate()
            if self.behavioral_process.is_alive(): self.behavioral_process.terminate()
            self.gaze_process.join(); self.behavioral_process.join()
        except Exception as e:
            print(f"Error stopping processes: {e}")
        print("Monitoring stopped.")