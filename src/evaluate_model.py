# evaluate_model.py

import pandas as pd
import numpy as np
import os
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, confusion_matrix
import joblib

def evaluate_performance(username, project_root):
    """
    Evaluates the IsolationForest model using a manually labeled test dataset.
    """
    print(f"--- Starting Model Evaluation for {username} ---")

    DATA_FOLDER = os.path.join(project_root, 'data')
    test_file = os.path.join(DATA_FOLDER, f'test_data_{username}.csv')

    try:
        df = pd.read_csv(test_file)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
    except FileNotFoundError:
        print(f"ERROR: Test file '{test_file}' not found.")
        return

    # --- Feature Engineering (Identical to your trainer) ---
    # This section should be an exact copy of the feature engineering
    # logic from your model_trainer.py to ensure consistency.
    TIME_WINDOW_SECONDS = 10
    df.set_index('timestamp', inplace=True)
    resampler = df.resample(f'{TIME_WINDOW_SECONDS}s')
    features = []
    ground_truth_labels = []

    for name, group in resampler:
        if group.empty: continue

        # Check the dominant label in the window for ground truth
        # We assume the label for the window is the mode (most common) label
        if 'ground_truth' in group.columns and not group['ground_truth'].empty:
            label = group['ground_truth'].mode()[0]
            ground_truth_labels.append(label)
        else:
            continue # Skip windows without a ground truth label

        # --- Your feature calculation logic from model_trainer.py goes here ---
        keystroke_rate = group[group['event_type'] == 'key_press'].shape[0] / TIME_WINDOW_SECONDS
        mouse_speed = pd.to_numeric(group[group['event_type'] == 'mouse_speed_px_s']['details'], errors='coerce').mean()
        blinks = group['is_blinking'].eq(True).sum()
        gaze_shifts = group['gaze_direction'].nunique()
        window_switches = group[group['event_type'] == 'window_change'].shape[0]

        features.append({
            'keystroke_rate': keystroke_rate,
            'mouse_speed': mouse_speed if not np.isnan(mouse_speed) else 0,
            'blink_count': blinks,
            'gaze_shifts': gaze_shifts,
            'window_switches': window_switches
        })

    if not features:
        print("Could not engineer any features from the test file.")
        return

    feature_df = pd.DataFrame(features)
    y_true = np.array(ground_truth_labels)

    # --- Train a temporary model ONLY on the "normal" data ---
    X_train = feature_df[y_true == 1] # Use only focused data for training
    
    if X_train.empty:
        print("No 'normal' data found in the test file to train the model.")
        return

    model = IsolationForest(contamination='auto', random_state=42)
    model.fit(X_train)

    # --- Evaluate the model on the ENTIRE test dataset ---
    X_test = feature_df
    y_pred = model.predict(X_test)

    print("\n--- Evaluation Results ---")
    print(classification_report(y_true, y_pred, target_names=['Anomaly (-1)', 'Normal (1)']))

    print("--- Confusion Matrix ---")
    cm = confusion_matrix(y_true, y_pred)
    print("      [Predicted Anomaly, Predicted Normal]")
    print(f"Actual Anomaly: {cm[0]}")
    print(f"Actual Normal:  {cm[1]}")

# --- How to run this script ---
# 1. Make sure you have a 'test_data_{username}.csv' file in your 'data' folder.
# 2. Set the PROJECT_ROOT path correctly.
# 3. Call the function with your username.

# Example:
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
evaluate_performance('testingdata', PROJECT_ROOT)