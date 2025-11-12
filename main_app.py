# main_app.py

import random
import streamlit as st
import time
import pandas as pd
import os
import sys
import json
import cv2
import numpy as np
from multiprocessing import Process, Queue
from datetime import datetime
import threading

# --- Path Fix & Config ---
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.append(PROJECT_ROOT)

import mediapipe as mp
from src.gaze_tracker import GazeTracker
from src.behavioral_tracker import BehavioralTracker
from src.model_trainer import train_and_save_model
from src.monitoring_engine import MonitoringEngine
from src.interventions import show_breathing_exercise, show_distraction_intervention, show_fatigue_intervention, show_stretch_reminder, notify_puzzle_available, play_ambient_sound

DATA_FOLDER = os.path.join(PROJECT_ROOT, 'data')
PROFILES_FOLDER = os.path.join(PROJECT_ROOT, 'profiles')
MODELS_FOLDER = os.path.join(PROJECT_ROOT, 'models')

os.makedirs(DATA_FOLDER, exist_ok=True)
os.makedirs(PROFILES_FOLDER, exist_ok=True)
os.makedirs(MODELS_FOLDER, exist_ok=True)

# --- Helper Functions & Constants ---
EAR_THRESHOLD, EAR_CONSEC_FRAMES = 0.23, 1
EYE_CALIBRATION_SECONDS = 30
TYPING_TASK_SECONDS = 60
ALL_COLUMNS = ['timestamp', 'event_type', 'details', 'gaze_direction', 'is_blinking', 'ear', 'label']
PUZZLES = [
    # --- Existing Puzzles ---
    {"question": "I have cities, but no houses; forests, but no trees; and water, but no fish. What am I?", "answer": "A map"},
    {"question": "What has to be broken before you can use it?", "answer": "An egg"},
    {"question": "What is full of holes but still holds water?", "answer": "A sponge"},
    {"question": "What question can you never answer yes to?", "answer": "Are you asleep yet?"},
    {"question": "What is always in front of you but can’t be seen?", "answer": "The future"},
    
    # --- New Mathematical & Logical Puzzles ---
    {"question": "I am an odd number. Take away a letter and I become even. What number am I?", "answer": "Seven"},
    {"question": "A grandmother, two mothers, and two daughters went to a cafe and each had one cup of coffee. How many cups did they have in total?", "answer": "Three"},
    {"question": "If you multiply this number by any other number, the answer will always be the same. What number is this?", "answer": "Zero"},
    {"question": "Using only addition, how do you add eight 8s to get the number 1,000?", "answer": "888 + 88 + 8 + 8 + 8"},
    {"question": "What number follows this sequence: 1, 4, 9, 16, 25, ...?", "answer": "36"}
]

def get_focus_justification(live_metrics, profile):
    """Generates a text justification based on live vs baseline metrics."""
    justifications = []
    if not profile or not live_metrics: return "Awaiting data..."

    # PERCLOS Justification
    if 'baseline_perclos' in profile and live_metrics.get('perclos',0) > (profile['baseline_perclos'] /100) * 1.5:
        justifications.append("Higher than normal eye closure suggests increasing fatigue.")
        
    # Blink Rate Justification
    if 'baseline_blink_rate' in profile and live_metrics.get('blink_rate_bpm',0) > profile['baseline_blink_rate'] * 1.5:
        justifications.append("Blink rate is elevated, which can indicate visual strain or distraction.")
        
    # Keystroke Rate Justification
    if 'baseline_keystroke_rate' in profile and profile['baseline_keystroke_rate'] > 0:
        if live_metrics.get('keystroke_rate', 0) < profile['baseline_keystroke_rate'] * 0.5:
            justifications.append("Typing speed has decreased, potentially due to a loss of focus.")
    
    if not justifications:
        return "Behavioral patterns appear normal and consistent with your baseline."
        
    return " ".join(justifications)


def eye_aspect_ratio(eye_landmarks, frame_w, frame_h):
    coords = np.array([(lm.x * frame_w, lm.y * frame_h) for lm in eye_landmarks])
    A = np.linalg.norm(coords[1] - coords[5])
    B = np.linalg.norm(coords[2] - coords[4])
    C = np.linalg.norm(coords[0] - coords[3])
    return (A + B) / (2.0 * C) if C > 0 else 0.3

def get_existing_profiles():
    return [f.replace('profile_', '').replace('.json', '') for f in os.listdir(PROFILES_FOLDER) if f.startswith('profile_') and f.endswith('.json')]

def calculate_and_save_profile(profile_path, calibration_file_path):
    try:
        df = pd.read_csv(calibration_file_path)
        total_duration_seconds = EYE_CALIBRATION_SECONDS + TYPING_TASK_SECONDS
        
        keystrokes = df[df['event_type'] == 'key_press'].shape[0]
        baseline_keystroke_rate = keystrokes / total_duration_seconds

        with open(profile_path, 'r') as f: profile_data = json.load(f)
        profile_data.update({'baseline_keystroke_rate': round(baseline_keystroke_rate, 2)})
        
        mouse_speed_events = df[df['event_type'] == 'mouse_speed_px_s']
        speeds = pd.to_numeric(mouse_speed_events['details'], errors='coerce').dropna()
        profile_data['baseline_mouse_speed'] = round(speeds.mean(), 2) if not speeds.empty else 0

        with open(profile_path, 'w') as f: json.dump(profile_data, f, indent=4)
        return True
    except Exception as e:
        st.error(f"Failed to calculate profile: {e}"); return False

# --- Process Target Functions ---
def run_gaze_tracker(data_queue):
    GazeTracker(data_queue).run()

def run_behavioral_tracker(log_queue):
    BehavioralTracker(lambda data: log_queue.put(data)).start()
    while True: time.sleep(1)

# --- Main App Logic ---
st.set_page_config(layout="centered", page_title="Cognitive Focus")
st.title("Cognitive Focus")

if 'username' not in st.session_state:
    st.session_state.username = None

if st.session_state.username is None:
    st.header("Select or Create a Profile")
    existing_profiles = get_existing_profiles()
    if existing_profiles:
        selected_profile = st.selectbox("Choose a profile:", options=existing_profiles)
        if st.button("Login"):
            st.session_state.username = selected_profile
            st.rerun()
    new_username = st.text_input("Or create a new one:")
    if st.button("Create and Setup"):
        if new_username and new_username not in existing_profiles:
            st.session_state.username = new_username.lower().strip()
            st.session_state.stage = 'eye_calibration'
            st.rerun()
        else:
            st.error("Invalid or duplicate username.")
else:
    username = st.session_state.username
    PROFILE_PATH = os.path.join(PROFILES_FOLDER, f"profile_{username}.json")
    CALIBRATION_FILE = os.path.join(DATA_FOLDER, f"calibration_{username}.csv")
    
    st.sidebar.success(f"Logged in as: **{username}**")
    if st.sidebar.button("Logout"):
        if st.session_state.get('monitoring_on'):
            if 'engine_instance' in st.session_state: st.session_state.engine_instance.stop()
        for key in list(st.session_state.keys()): del st.session_state[key]
        st.rerun()
    
    model_files_exist = any(f.startswith('model_') and f.endswith(f'_{username}.joblib') for f in os.listdir(MODELS_FOLDER))
    setup_complete = os.path.exists(PROFILE_PATH) and os.path.exists(CALIBRATION_FILE) and model_files_exist

    if not setup_complete:
        # --- CALIBRATION WIZARD ---
        if 'stage' not in st.session_state:
            st.session_state.stage = 'eye_calibration'

        if st.session_state.stage == 'eye_calibration':
            st.header(f"Step 1: Eye & Reading Baseline ({EYE_CALIBRATION_SECONDS}s)")
            st.info("Please look at the camera and blink normally. This will establish your baseline for reading.")
            if st.button("Start Calibration"):
                log_data = []
                behavioral_queue = Queue()
                behavioral_process = Process(target=run_behavioral_tracker, args=(behavioral_queue,), daemon=True)
                behavioral_process.start()

                mp_face_mesh = mp.solutions.face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)
                mp_drawing = mp.solutions.drawing_utils
                mp_drawing_styles = mp.solutions.drawing_styles
                LEFT_EYE_LM_INDICES, RIGHT_EYE_LM_INDICES = [362, 385, 387, 263, 373, 380], [33, 160, 158, 133, 153, 144]
                
                frame_placeholder, progress_bar = st.empty(), st.progress(0)
                cap = cv2.VideoCapture(0)
                
                frames_collected, closed_eye_frames, total_blinks, ear_consec_counter = 0, 0, 0, 0
                start_time = time.time()
                while time.time() - start_time < EYE_CALIBRATION_SECONDS:
                    while not behavioral_queue.empty(): log_data.append(behavioral_queue.get())
                    ret, frame = cap.read()
                    if not ret: break
                    
                    results = mp_face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    frames_collected += 1
                    
                    if results.multi_face_landmarks:
                        face_landmarks = results.multi_face_landmarks[0].landmark
                        frame_h, frame_w, _ = frame.shape
                        left_ear = eye_aspect_ratio([face_landmarks[i] for i in LEFT_EYE_LM_INDICES], frame_w, frame_h)
                        right_ear = eye_aspect_ratio([face_landmarks[i] for i in RIGHT_EYE_LM_INDICES], frame_w, frame_h)
                        avg_ear = (left_ear + right_ear) / 2.0
                        is_blinking = False
                        if avg_ear < EAR_THRESHOLD:
                            closed_eye_frames += 1; ear_consec_counter += 1
                        else:
                            if ear_consec_counter >= EAR_CONSEC_FRAMES:
                                total_blinks += 1; is_blinking = True
                            ear_consec_counter = 0
                        log_data.append({'timestamp': datetime.now().isoformat(), 'is_blinking': is_blinking, 'ear': avg_ear})
                        mp_drawing.draw_landmarks(image=frame, landmark_list=results.multi_face_landmarks[0], connections=mp.solutions.face_mesh.FACEMESH_TESSELATION, landmark_drawing_spec=None, connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style())

                    frame_placeholder.image(frame, channels="BGR")
                    progress_bar.progress(min(1.0, (time.time() - start_time) / EYE_CALIBRATION_SECONDS))

                behavioral_process.terminate(); behavioral_process.join()
                cap.release(); mp_face_mesh.close()
                progress_bar.progress(1.0)
                
                if frames_collected > 0:
                    perclos = (closed_eye_frames / frames_collected) * 100
                    blink_rate_bpm = (total_blinks / EYE_CALIBRATION_SECONDS) * 60
                    profile_data = {'baseline_blink_rate': blink_rate_bpm, 'baseline_perclos': perclos}
                    with open(PROFILE_PATH, 'w') as f: json.dump(profile_data, f, indent=4)
                    
                    df = pd.DataFrame(log_data); df['label'] = 'READING'
                    df = df.reindex(columns=ALL_COLUMNS)
                    df.to_csv(CALIBRATION_FILE, index=False, mode='w', header=True)
                    
                    st.success("Reading & Eye baseline saved!")
                    st.session_state.stage = 'typing_task'
                    time.sleep(1); st.rerun()

        elif st.session_state.stage == 'typing_task':
            st.header(f"Step 2: Focused Typing Baseline ({TYPING_TASK_SECONDS // 60} min)")
            if st.button("Start Typing Task"):
                log_data = []; gaze_queue, behavioral_queue = Queue(), Queue()
                gaze_process = Process(target=run_gaze_tracker, args=(gaze_queue,), daemon=True)
                behavioral_process = Process(target=run_behavioral_tracker, args=(behavioral_queue,), daemon=True)
                gaze_process.start(); behavioral_process.start()
                st.info("Collecting typing data..."); progress_bar = st.progress(0)
                start_time = time.time()
                while time.time() - start_time < TYPING_TASK_SECONDS:
                    while not gaze_queue.empty(): log_data.append(gaze_queue.get())
                    while not behavioral_queue.empty(): log_data.append(behavioral_queue.get())
                    time.sleep(0.1)
                    progress_bar.progress(min(1.0, (time.time() - start_time) / TYPING_TASK_SECONDS))
                
                st.info("Stopping trackers..."); progress_bar.progress(1.0)
                gaze_process.terminate(); behavioral_process.terminate(); gaze_process.join(); behavioral_process.join()
                
                if log_data:
                    df = pd.DataFrame(log_data); df['label'] = 'TYPING'
                    df = df.reindex(columns=ALL_COLUMNS)
                    df.to_csv(CALIBRATION_FILE, index=False, mode='a', header=False)
                    if calculate_and_save_profile(PROFILE_PATH, CALIBRATION_FILE):
                        with st.spinner("Training context-aware models..."):
                            if train_and_save_model(username, PROJECT_ROOT):
                                st.success("Models trained!"); st.session_state.stage = 'complete'; st.rerun()

        elif st.session_state.stage == 'complete':
             st.success("Setup Complete!"); st.balloons()
             if st.button("Go to Dashboard"): st.rerun()
    else:
        # --- MAIN MONITORING DASHBOARD ---
        

        if "monitoring_on" not in st.session_state:
            st.session_state.update({
                "monitoring_on": False, "live_status": "Not Monitoring", "current_puzzle": None,
                "live_metrics": {}, "puzzle_answer_input": "", "live_activity": "N/A", 
                "live_window": "N/A", "live_gaze": "N/A", "puzzle_cooldown_until": 0
            })

        # --- NEW: Puzzle Dialog Logic ---
        # This now uses the correct syntax for st.dialog
        if st.session_state.get("current_puzzle"):
            if time.time() > st.session_state.get("puzzle_expiry_time", float('inf')):
                # If expired, clear the puzzle state and rerun to close the dialog
                st.session_state.current_puzzle = None
                st.session_state.puzzle_cooldown_until = time.time() + 15
                st.rerun()
            else:
                # If not expired, define and show the dialog function
                @st.dialog("🧠 Cognitive Reset Puzzle", dismissible=True)
                def show_puzzle():
                    puzzle = st.session_state.current_puzzle
                    expiry_time = st.session_state.puzzle_expiry_time
                    time_left = expiry_time - time.time()

                    st.info(f"Auto-closes in **{int(time_left)}** seconds.")
                    st.write(puzzle['question'])
                    
                    ans = st.text_input("Your Answer:", key="puzzle_answer_input")
                    
                    col1, col2 = st.columns([3, 1])
                    with col1:
                        if st.button("Submit Answer", use_container_width=True):
                            if ans.lower().strip() == puzzle['answer'].lower():
                                st.success("Correct! Great job refocusing. ✨")
                                st.balloons(); time.sleep(2)
                                st.session_state.current_puzzle = None
                                st.session_state.puzzle_cooldown_until = time.time() + 15
                                st.rerun()
                            else:
                                st.error("Not quite. Take another look!")
                    with col2:
                        # NEW: Add a close button
                        if st.button("Close", use_container_width=True):
                            st.session_state.current_puzzle = None
                            
                            st.rerun()
                
                show_puzzle()

        st.header("Cognitive Focus Dashboard")

        if not st.session_state.monitoring_on:
            if st.button("🚀 Start Monitoring"):
                try:
                    st.session_state.update({"monitoring_on": True, "alert_queue": Queue()})
                    engine = MonitoringEngine(username, st.session_state.alert_queue)
                    st.session_state.update({"monitor_thread": threading.Thread(target=engine.run, daemon=True), "engine_instance": engine})
                    st.session_state.monitor_thread.start()
                    st.rerun()
                except FileNotFoundError as e:
                    st.error(f"Error: Models not found for {username}. Please delete the profile and restart setup.")
                    st.session_state.monitoring_on = False
        else:
            
            

            # --- Main Dashboard UI ---
            st.success("Monitoring is active...")
            col1, col2 = st.columns(2)

            with col1:
                status_placeholder = st.empty()
                justification_placeholder = st.empty()
            
            with col2:
                st.subheader("Performance vs. Baseline")
                perclos_col, blink_col, typing_col = st.columns(3)
                st.subheader("Live Context")
                activity_placeholder, window_placeholder, gaze_placeholder = st.empty(), st.empty(), st.empty()
            
            if st.button("⏹️ Stop Monitoring"):
                if 'engine_instance' in st.session_state: st.session_state.engine_instance.stop()
                st.session_state.monitoring_on = False
                st.session_state.current_puzzle = None
                st.rerun()

            # Process alerts from the monitoring engine
            while not st.session_state.alert_queue.empty():
                live_data = st.session_state.alert_queue.get()
                
                # Explicitly update session state with correct keys
                if 'status' in live_data:
                    st.session_state.live_status = live_data['status']
                if 'live_metrics' in live_data:
                    st.session_state.live_metrics = live_data['live_metrics']
                if 'active_window' in live_data:
                    st.session_state.live_window = live_data['active_window']
                if 'activity' in live_data:
                    st.session_state.live_activity = live_data['activity']
                if 'gaze_direction' in live_data:
                    st.session_state.live_gaze = live_data['gaze_direction']
                
                intervention_type = live_data.get('intervention')
                cooldown_active = time.time() < st.session_state.get("puzzle_cooldown_until", 0)
                if intervention_type and not st.session_state.get("current_puzzle") and not cooldown_active:
                    if intervention_type == "cognitive_puzzle":
                        notify_puzzle_available()
                        st.session_state.current_puzzle = random.choice(PUZZLES)
                        st.session_state.puzzle_expiry_time = time.time() + 30
                        st.session_state.puzzle_answer_input = ""
                        st.rerun()
                    elif intervention_type == "breathing_exercise":
                        show_breathing_exercise()
                    elif intervention_type == "stretch_reminder":
                        show_stretch_reminder()
                    elif intervention_type =="play_ambient_sound":
                        play_ambient_sound()

            # --- Update all UI placeholders ---
            status = st.session_state.get('live_status')
            if status == 'FOCUSED': status_placeholder.metric("Focus Level", "Focused ✅")
            elif status == 'ANOMALY': status_placeholder.metric("Focus Level", "Distraction Detected ⚠️", delta_color="inverse")
            elif status == 'FATIGUE': status_placeholder.metric("Focus Level", "Fatigue Detected 😴", delta_color="inverse")
            
            try:
                with open(PROFILE_PATH, 'r') as f: user_profile = json.load(f)
            except Exception: user_profile = {}
            
            justification_placeholder.info(f"**Analysis:** {get_focus_justification(st.session_state.live_metrics, user_profile)}")
            
            live_metrics = st.session_state.live_metrics
            with perclos_col:
                st.metric("Live PERCLOS", f"{live_metrics.get('perclos', 0):.1%}")
                st.text(f"Baseline: {user_profile.get('baseline_perclos', 0):.1f}%")
            with blink_col:
                st.metric("Live Blinks", f"{live_metrics.get('blink_rate_bpm', 0):.1f} BPM")
                st.text(f"Baseline: {user_profile.get('baseline_blink_rate', 0):.1f}")
            with typing_col:
                st.metric("Live Typing", f"{live_metrics.get('keystroke_rate', 0):.2f} KPS")
                st.text(f"Baseline: {user_profile.get('baseline_keystroke_rate', 0):.2f}")

            activity_placeholder.text(f"💻 Activity: {st.session_state.get('live_activity', 'N/A')}")
            window_title = st.session_state.get('live_window', 'N/A')
            truncated_title = (window_title[:35] + '...') if len(window_title) > 35 else window_title
            window_placeholder.text(f"🪟 Window: {truncated_title}")
            gaze_placeholder.text(f"👀 Gaze: {st.session_state.get('live_gaze', 'N/A')}")
            
            if st.session_state.current_puzzle is None:
                time.sleep(1)
                st.rerun()

    # if st.sidebar.button("Logout"):
    #     if st.session_state.get('monitoring_on'):
    #         if 'engine_instance' in st.session_state: st.session_state.engine_instance.stop()
    #     for key in list(st.session_state.keys()): del st.session_state[key]
    #     st.rerun()