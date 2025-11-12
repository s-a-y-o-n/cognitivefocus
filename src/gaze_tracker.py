# src/gaze_tracker.py

import cv2
import mediapipe as mp
import numpy as np
from datetime import datetime

# --- NORMAL THRESHOLDS ---
# Gaze is considered "RIGHT" if the ratio is below 0.45
# Gaze is considered "LEFT" if the ratio is above 0.55
# The space between 0.45 and 0.55 is the "CENTER" dead zone.
GAZE_RATIO_THRESHOLD_RIGHT = 0.45
GAZE_RATIO_THRESHOLD_LEFT = 0.55

# Other constants
EAR_THRESHOLD = 0.23
FRAME_SKIP = 1

class GazeTracker:
    def __init__(self, data_queue, camera_index: int = 0):
        self.data_queue = data_queue
        self.camera_index = camera_index
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = None
        self.running = False

        # Eye landmark indices from MediaPipe
        self.LEFT_EYE_LM = [33, 160, 158, 133, 153, 144]
        self.RIGHT_EYE_LM = [362, 385, 387, 263, 373, 380]
        self.LEFT_IRIS = 473
        self.RIGHT_IRIS = 468

    def _get_ear(self, landmarks):
        """Calculates Eye Aspect Ratio (EAR) using the standard 6-point method."""
        try:
            p1, p2, p3, p4, p5, p6 = landmarks
            # Vertical eye landmarks
            A = np.linalg.norm(p2 - p6)
            B = np.linalg.norm(p3 - p5)
            # Horizontal eye landmarks
            C = np.linalg.norm(p1 - p4)
            if C == 0: return 0.3 # Default for safety
            return (A + B) / (2.0 * C)
        except:
            return 0.3

    def _get_gaze_ratio(self, eye_points, iris_point):
        """Calculates a normalized horizontal ratio of the iris position within the eye landmarks."""
        try:
            eye_left_bound = eye_points[0][0]  # Leftmost point's x-coordinate
            eye_right_bound = eye_points[3][0] # Rightmost point's x-coordinate
            eye_width = eye_right_bound - eye_left_bound
            
            if eye_width == 0: return 0.5

            iris_x = iris_point[0]
            ratio = (iris_x - eye_left_bound) / eye_width
            return np.clip(ratio, 0, 1) # Ensure value is between 0 and 1
        except:
            return 0.5

    def run(self):
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            raise RuntimeError("❌ Cannot open camera.")

        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1, refine_landmarks=True,
            min_detection_confidence=0.5, min_tracking_confidence=0.5
        )
        self.running = True

        try:
            while self.running:
                ret, frame = cap.read()
                if not ret: continue

                frame_h, frame_w, _ = frame.shape
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                results = self.face_mesh.process(rgb)
                rgb.flags.writeable = True

                record = {
                    "timestamp": datetime.now().isoformat(), "ear": None,
                    "is_blinking": False, "gaze_direction": "CENTER"
                }

                if results.multi_face_landmarks:
                    all_landmarks = results.multi_face_landmarks[0].landmark
                    
                    # Convert landmarks to pixel coordinates for calculations
                    landmarks_px = np.array([(lm.x * frame_w, lm.y * frame_h) for lm in all_landmarks])

                    # --- Blink Detection ---
                    left_eye_points = landmarks_px[self.LEFT_EYE_LM]
                    right_eye_points = landmarks_px[self.RIGHT_EYE_LM]
                    left_ear = self._get_ear(left_eye_points)
                    right_ear = self._get_ear(right_eye_points)
                    avg_ear = (left_ear + right_ear) / 2.0
                    
                    record["ear"] = avg_ear
                    record["is_blinking"] = avg_ear < EAR_THRESHOLD
                    
                    # --- Gaze Detection (Corrected Logic) ---
                    left_iris_point = landmarks_px[self.LEFT_IRIS]
                    right_iris_point = landmarks_px[self.RIGHT_IRIS]

                    left_eye_ratio = self._get_gaze_ratio(left_eye_points, left_iris_point)
                    right_eye_ratio = self._get_gaze_ratio(right_eye_points, right_iris_point)
                    
                    avg_gaze_ratio = (left_eye_ratio + right_eye_ratio) / 2.0
                    
                    # print(f"Gaze Ratio: {avg_gaze_ratio:.2f}") # Uncomment to fine-tune

                    # A higher ratio means looking LEFT, a lower ratio means looking RIGHT
                    if avg_gaze_ratio > GAZE_RATIO_THRESHOLD_LEFT:
                        record["gaze_direction"] = "LEFT"
                    elif avg_gaze_ratio < GAZE_RATIO_THRESHOLD_RIGHT:
                        record["gaze_direction"] = "RIGHT"
                    else:
                        record["gaze_direction"] = "CENTER"

                try:
                    self.data_queue.put(record)
                except Exception: pass

        except KeyboardInterrupt: pass
        finally:
            cap.release()
            if self.face_mesh: self.face_mesh.close()
            self.running = False

    def stop(self):
        self.running = False