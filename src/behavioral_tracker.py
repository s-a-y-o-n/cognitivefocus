"""
BehavioralTracker
-----------------
Tracks user keyboard, mouse, and window activity in real time.

Outputs structured event dictionaries via a provided callback:
{
    'timestamp': ISO timestamp,
    'event_type': <string>,
    'details': <string or numeric>
}

Designed to run safely inside a multiprocessing or threaded context
with Streamlit and MonitoringEngine integration.
"""

import time
import math
import threading
from collections import deque
from pynput import mouse, keyboard
from datetime import datetime
import pygetwindow as gw

class BehavioralTracker:
    def __init__(self, log_callback):
        """
        log_callback: callable(dict) → Receives each event record.
        """
        self.log_callback = log_callback
        self.pressed_keys = set()
        self.mouse_movements = deque(maxlen=2000)

        # Thread management
        self._stop_event = threading.Event()

        # Listeners
        self.keyboard_listener = keyboard.Listener(
            on_press=self._on_press,
            on_release=self._on_release
        )
        self.mouse_listener = mouse.Listener(
            on_move=self._on_move,
            on_click=self._on_click,
            on_scroll=self._on_scroll
        )

        # Background threads
        self.aggregator_thread = threading.Thread(target=self._aggregate_mouse_data, daemon=True)
        self.window_tracker_thread = threading.Thread(target=self._track_active_window, daemon=True)

    # ------------------------------------------------------------------
    # Utility logger
    # ------------------------------------------------------------------
    def _log(self, event_type, details):
        """Send event dictionary to callback."""
        try:
            data = {
                "timestamp": datetime.now().isoformat(),
                "event_type": event_type,
                "details": details
            }
            self.log_callback(data)
        except Exception:
            pass  # Never crash background threads on callback error

    # ------------------------------------------------------------------
    # Keyboard and Mouse Listeners
    # ------------------------------------------------------------------
    def _on_press(self, key):
        try:
            k = getattr(key, "char", str(key))
        except Exception:
            k = str(key)
        self.pressed_keys.add(k)
        self._log("key_press", k)

    def _on_release(self, key):
        try:
            k = getattr(key, "char", str(key))
        except Exception:
            k = str(key)
        if k in self.pressed_keys:
            self.pressed_keys.remove(k)
        self._log("key_release", k)

    def _on_click(self, x, y, button, pressed):
        action = "pressed" if pressed else "released"
        self._log(f"mouse_click_{action}", f"{button}@({x},{y})")

    def _on_scroll(self, x, y, dx, dy):
        self._log("mouse_scroll", f"dx={dx},dy={dy}@({x},{y})")

    def _on_move(self, x, y):
        """Store recent mouse coordinates for aggregation."""
        self.mouse_movements.append({"timestamp": time.time(), "pos": (x, y)})

    # ------------------------------------------------------------------
    # Mouse movement aggregation
    # ------------------------------------------------------------------
    def _aggregate_mouse_data(self):
        """
        Every 5 seconds, computes:
        - total mouse distance moved
        - average mouse speed (px/sec)
        """
        while not self._stop_event.is_set():
            time.sleep(5)

            movements_copy = list(self.mouse_movements)
            self.mouse_movements.clear()

            if len(movements_copy) < 2:
                continue

            total_distance = 0.0
            total_time = movements_copy[-1]["timestamp"] - movements_copy[0]["timestamp"]
            if total_time <= 0:
                continue

            for i in range(1, len(movements_copy)):
                x1, y1 = movements_copy[i - 1]["pos"]
                x2, y2 = movements_copy[i]["pos"]
                total_distance += math.hypot(x2 - x1, y2 - y1)

            avg_speed = total_distance / total_time
            self._log("mouse_distance_px", f"{total_distance:.2f}")
            self._log("mouse_speed_px_s", f"{avg_speed:.2f}")

    # ------------------------------------------------------------------
    # Active window tracking
    # ------------------------------------------------------------------
    def _track_active_window(self):
        """Checks active window title every second and logs when it changes."""
        last_title = None
        while not self._stop_event.is_set():
            try:
                active_window = gw.getActiveWindow()
                title = active_window.title if active_window else "No Active Window"
            except Exception:
                title = "Unknown Window"

            if title != last_title:
                self._log("window_change", title)
                last_title = title

            time.sleep(1)

    # ------------------------------------------------------------------
    # Public control methods
    # ------------------------------------------------------------------
    def start(self):
        """Starts all listeners and background threads."""
        self._stop_event.clear()
        self.keyboard_listener.start()
        self.mouse_listener.start()
        self.aggregator_thread.start()
        self.window_tracker_thread.start()
        print("[BehavioralTracker] Started successfully.")

    def stop(self):
        """Stops all listeners and threads cleanly."""
        self._stop_event.set()
        try:
            self.keyboard_listener.stop()
            self.mouse_listener.stop()
        except Exception:
            pass
        print("[BehavioralTracker] Stopped successfully.")
