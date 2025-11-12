# src/model_trainer.py

import pandas as pd
import numpy as np
import os
from sklearn.ensemble import IsolationForest
import joblib

def train_and_save_model(username, project_root):
    """
    Loads calibration data, separates it by activity (e.g., TYPING, READING),
    and trains a separate anomaly detection model for each activity.
    """
    print(f"Starting context-aware model training for user: {username}")
    
    # --- Configuration and Data Loading ---
    TIME_WINDOW_SECONDS = 10
    DATA_FOLDER = os.path.join(project_root, 'data')
    MODELS_FOLDER = os.path.join(project_root, 'models')
    
    calibration_file = os.path.join(DATA_FOLDER, f'calibration_{username}.csv')
    
    try:
        df = pd.read_csv(calibration_file)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
    except (FileNotFoundError, KeyError):
        print(f"Error: Calibration file for user {username} not found or is invalid.")
        return False

    # --- Train a separate model for each activity ---
    if 'label' not in df.columns:
        print("Error: 'label' column not found in calibration data. Cannot perform context-aware training.")
        return False
        
    activities = df['label'].unique()

    for activity in activities:
        print(f"\n--- Training model for activity: {activity} ---")
        
        activity_df = df[df['label'] == activity].copy()
        if activity_df.empty:
            print(f"Skipping '{activity}' as no data was found.")
            continue
            
        activity_df.set_index('timestamp', inplace=True)

        # --- Feature Engineering ---
        resampler = activity_df.resample(f'{TIME_WINDOW_SECONDS}s')
        features = []
        for name, group in resampler:
            if group.empty: continue
            
            keystroke_rate = group[group['event_type'] == 'key_press'].shape[0] / TIME_WINDOW_SECONDS
            mouse_speed = pd.to_numeric(group[group['event_type'] == 'mouse_speed_px_s']['details'], errors='coerce').mean()
            blinks = group['is_blinking'].eq(True).sum() if 'is_blinking' in group.columns else 0
            gaze_shifts = group['gaze_direction'].nunique() if 'gaze_direction' in group.columns else 0
            window_switches = group[group['event_type'] == 'window_change'].shape[0]

            features.append({
                'keystroke_rate': keystroke_rate,
                'mouse_speed': mouse_speed if not np.isnan(mouse_speed) else 0,
                'blink_count': blinks,
                'gaze_shifts': gaze_shifts,
                'window_switches': window_switches
            })

        if not features:
            print(f"Error: No features could be engineered for activity '{activity}'.")
            continue
            
        feature_df = pd.DataFrame(features)
        
        # --- Model Training ---
        model = IsolationForest(contamination='auto', random_state=42)
        model.fit(feature_df)
        
        # --- Save the Model with an activity-specific name ---
        os.makedirs(MODELS_FOLDER, exist_ok=True)
        model_path = os.path.join(MODELS_FOLDER, f'model_{activity.lower()}_{username}.joblib')
        joblib.dump(model, model_path)
        
        print(f"Model for '{activity}' saved successfully to: {model_path}")
        
    return True