"""
Gesture Mouse Controller — Flick & Pinch-Drag Edition (MediaPipe 0.10+)
=======================================================================
Requirements:
    pip install opencv-python mediapipe pyautogui

Controls:
    - Index fingertip                   → moves the mouse (smoothed)
    - Quick downward flick (index)      → left click
    - Two flicks within 0.45s           → double click
    - Pinch index+thumb & hold (0.30s)  → drag (open to release)
    - Press Q                           → quit

On first run, downloads hand_landmarker.task (~9 MB) automatically if absent.
"""

import cv2
import mediapipe as mp
import pyautogui
import time
import math
import urllib.request
import os
import sys
from collections import deque

# ── Safety ────────────────────────────────────────────────────────────────────
pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0

# ── Tuneable constants ─────────────────────────────────────────────────────────
SMOOTHING           = 0.18   # cursor smoothing (0=frozen, 1=raw)
MOVE_ZONE           = 0.75   # active camera region mapped to full screen

# Flick detection
FLICK_VEL_THRESHOLD = 0.022  # downward velocity spike to count as a flick
                              # (fraction of frame height per frame, ~normalized)
FLICK_RECOVERY      = 0.008  # finger must come back up this much before next flick
DOUBLE_CLICK_WINDOW = 0.45   # seconds between two flicks = double click
FLICK_COOLDOWN      = 0.15   # min seconds between any two flick detections

# Pinch-to-drag
PINCH_THRESHOLD     = 0.052  # index-thumb distance / hand scale to enter pinch
PINCH_RELEASE       = 0.075  # must open wider than this to release drag
DRAG_HOLD_SEC       = 0.30   # seconds pinch must be held before drag starts
                              # (shorter = treated as a regular flick/click)
# ──────────────────────────────────────────────────────────────────────────────

IDX_TIP   = 8
THUMB_TIP = 4

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "hand_landmarker.task")
MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)

def download_model():
    if os.path.exists(MODEL_PATH):
        return
    print("📥  Downloading hand landmark model (~9 MB, once only)...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("✅  Model downloaded.")
    except Exception as e:
        print(f"❌  Download failed: {e}")
        print(f"    Download manually from:\n    {MODEL_URL}")
        print(f"    Place '{MODEL_PATH}' next to this script.")
        sys.exit(1)

def dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)

def lerp(prev, target, alpha):
    return prev + alpha * (target - prev)

def draw_skeleton(frame, landmarks, w, h):
    connections = [
        (0,1),(1,2),(2,3),(3,4),
        (0,5),(5,6),(6,7),(7,8),
        (0,9),(9,10),(10,11),(11,12),
        (0,13),(13,14),(14,15),(15,16),
        (0,17),(17,18),(18,19),(19,20),
        (5,9),(9,13),(13,17),
    ]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in connections:
        cv2.line(frame, pts[a], pts[b], (80, 180, 80), 1)
    for x, y in pts:
        cv2.circle(frame, (x, y), 3, (0, 230, 100), -1)


class FlickDetector:
    """
    Detects a sharp downward spike in Y velocity.
    Single flick = click. Two flicks within DOUBLE_CLICK_WINDOW = double click.

    Snapshot coords are captured the frame the flick is detected (BEFORE the
    finger has moved down), so clicks land at the intended position.
    """
    def __init__(self):
        self.prev_y           = None
        self.in_flick         = False
        self.last_flick_t     = 0.0
        self.pending_click    = False
        self.pending_t        = 0.0
        self.pending_snapshot = (0, 0)   # screen coords saved at first-flick onset
        self.vel_history      = deque(maxlen=3)
        self.flash_frames     = 0

    def update(self, y_norm, now, screen_xy):
        """
        y_norm:    index tip Y in 0..1 (increases downward)
        screen_xy: (sx, sy) smoothed screen position THIS frame — captured
                   before the flick moves the cursor, passed in from main loop
        Returns: (action, snapshot_xy)
            action      — None | 'click' | 'double'
            snapshot_xy — screen coords to click at (only valid when action != None)
        """
        action   = None
        snap     = screen_xy   # default; overridden for pending flush

        if self.prev_y is None:
            self.prev_y = y_norm
            return None, snap

        vel = y_norm - self.prev_y
        self.prev_y = y_norm
        self.vel_history.append(vel)

        avg_vel = sum(self.vel_history) / len(self.vel_history)

        # ── Detect flick onset ────────────────────────────────────────────────
        if avg_vel > FLICK_VEL_THRESHOLD and not self.in_flick:
            if (now - self.last_flick_t) > FLICK_COOLDOWN:
                self.in_flick     = True
                self.last_flick_t = now
                self.flash_frames = 6

                if self.pending_click and (now - self.pending_t) < DOUBLE_CLICK_WINDOW:
                    # Second flick — double click at the FIRST flick's snapshot
                    action = 'double'
                    snap   = self.pending_snapshot
                    self.pending_click = False
                else:
                    # First flick — snapshot position RIGHT NOW, before finger drops
                    self.pending_click    = True
                    self.pending_t        = now
                    self.pending_snapshot = screen_xy   # ← the key fix

        # ── Reset once finger lifts back up ──────────────────────────────────
        if avg_vel < -FLICK_RECOVERY:
            self.in_flick = False

        # ── Flush pending single click once double-click window expires ───────
        if self.pending_click and (now - self.pending_t) >= DOUBLE_CLICK_WINDOW:
            action = 'click'
            snap   = self.pending_snapshot   # use saved position
            self.pending_click = False

        if self.flash_frames > 0:
            self.flash_frames -= 1

        return action, snap

    @property
    def flashing(self):
        return self.flash_frames > 0


class DragController:
    """
    Pinch index+thumb and HOLD for DRAG_HOLD_SEC → mouseDown (drag starts).
    Open fingers wider than PINCH_RELEASE → mouseUp (drag ends).
    While dragging, FlickDetector is suppressed so flicks do not fire clicks.
    """
    def __init__(self):
        self.pinch_start_t = None
        self.dragging      = False

    def update(self, is_pinching, now):
        action = None
        if is_pinching:
            if self.pinch_start_t is None:
                self.pinch_start_t = now
            elif not self.dragging:
                if (now - self.pinch_start_t) >= DRAG_HOLD_SEC:
                    pyautogui.mouseDown()
                    self.dragging = True
                    action = "start"
                    print("🤏  Drag START")
        else:
            if self.dragging:
                pyautogui.mouseUp()
                self.dragging = False
                action = "stop"
                print("🤏  Drag STOP")
            self.pinch_start_t = None
        return action

    @property
    def hold_progress(self):
        if self.pinch_start_t is None or self.dragging:
            return 1.0 if self.dragging else 0.0
        return min((time.time() - self.pinch_start_t) / DRAG_HOLD_SEC, 1.0)


def main():
    download_model()

    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌  Could not open webcam. Try VideoCapture(1).")
        sys.exit(1)

    screen_w, screen_h = pyautogui.size()
    smooth_x = screen_w / 2.0
    smooth_y = screen_h / 2.0

    flick = FlickDetector()
    drag  = DragController()

    print("✅  Gesture mouse running.")
    print("    Flick index finger DOWN quickly → click.")
    print("    Two quick flicks               → double click.")
    print("    Pinch index+thumb and HOLD     → drag (open to release).")
    print("    Press Q to quit.\n")

    try:
        with mp_vision.HandLandmarker.create_from_options(options) as detector:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("⚠️  Frame grab failed.")
                    break

                frame = cv2.flip(frame, 1)
                h, w  = frame.shape[:2]
                now   = time.time()

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                )
                result = detector.detect(mp_image)

                # HUD border
                bx1 = int(w*(1-MOVE_ZONE)/2)
                by1 = int(h*(1-MOVE_ZONE)/2)
                bx2 = int(w*(1+MOVE_ZONE)/2)
                by2 = int(h*(1+MOVE_ZONE)/2)
                cv2.rectangle(frame, (bx1,by1), (bx2,by2), (70,70,70), 1)
                cv2.putText(frame, "Gesture Mouse  |  Q to quit",
                    (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180,180,180), 1)

                if result.hand_landmarks:
                    lm  = result.hand_landmarks[0]
                    idx = lm[IDX_TIP]

                    draw_skeleton(frame, lm, w, h)

                    # ── Move cursor ───────────────────────────────────────────────
                    margin = (1.0 - MOVE_ZONE) / 2.0
                    nx = max(0.0, min(1.0, (idx.x - margin) / MOVE_ZONE))
                    ny = max(0.0, min(1.0, (idx.y - margin) / MOVE_ZONE))

                    smooth_x = lerp(smooth_x, nx * screen_w, SMOOTHING)
                    smooth_y = lerp(smooth_y, ny * screen_h, SMOOTHING)
                    pyautogui.moveTo(int(smooth_x), int(smooth_y))

                    # ── Pinch detection (for drag) ────────────────────────────────
                    thumb      = lm[THUMB_TIP]
                    ref        = dist(lm[0], lm[5]) + 1e-6
                    pinch_d    = dist(idx, thumb) / ref
                    is_pinching = pinch_d < PINCH_THRESHOLD
                    # Only release if fingers open past the release threshold
                    if drag.dragging and pinch_d > PINCH_RELEASE:
                        is_pinching = False
                    elif drag.dragging:
                        is_pinching = True   # keep drag locked until release threshold

                    drag_action = drag.update(is_pinching, now)

                    # ── Flick detection (suppressed while dragging) ───────────────
                    action, snap_xy = None, (int(smooth_x), int(smooth_y))
                    if not drag.dragging and drag_action != 'start':
                        action, snap_xy = flick.update(idx.y, now, (int(smooth_x), int(smooth_y)))
                        if action == 'click':
                            pyautogui.click(*snap_xy)
                            print(f"🖱  Click  @ {snap_xy}")
                        elif action == 'double':
                            pyautogui.doubleClick(*snap_xy)
                            print(f"🖱🖱 Double @ {snap_xy}")
                    else:
                        flick.prev_y = None   # reset flick history during drag

                    # ── Visual feedback ───────────────────────────────────────────
                    ix = int(idx.x * w)
                    iy = int(idx.y * h)
                    tx = int(thumb.x * w)
                    ty = int(thumb.y * h)

                    if drag.dragging:
                        # Pulsing orange line between fingers while dragging
                        cv2.line(frame, (ix, iy), (tx, ty), (0, 140, 255), 3)
                        cv2.circle(frame, (ix, iy), 14, (0, 140, 255), 3)
                        cv2.putText(frame, "DRAGGING", (ix - 45, iy - 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 140, 255), 2)

                    elif is_pinching and drag.hold_progress < 1.0:
                        # Arc showing charge-up progress toward drag
                        progress = drag.hold_progress
                        angle    = int(360 * progress)
                        cv2.ellipse(frame, (ix, iy), (18, 18), -90, 0, angle,
                            (0, 200, 255), 3)
                        cv2.line(frame, (ix, iy), (tx, ty), (0, 200, 255), 2)
                        cv2.putText(frame, "HOLD...", (ix - 35, iy - 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 1)

                    elif flick.flashing:
                        is_double = (action == 'double')
                        label  = "DBL CLICK" if is_double else "CLICK"
                        colour = (0, 180, 255) if is_double else (0, 255, 80)
                        cv2.circle(frame, (ix, iy), 18, colour, 3)
                        cv2.putText(frame, label, (ix - 40, iy - 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)

                    else:
                        cv2.circle(frame, (ix, iy), 10, (0, 230, 100), 2)

                    # Velocity debug bar
                    vel_now = flick.vel_history[-1] if flick.vel_history else 0
                    bar_len = int(min(abs(vel_now) / FLICK_VEL_THRESHOLD, 1.0) * 80)
                    bar_col = (0, 80, 255) if vel_now > 0 else (80, 80, 80)
                    cv2.rectangle(frame, (w-20, h//2), (w-20+bar_len, h//2+10), bar_col, -1)
                    cv2.putText(frame, "flick", (w-90, h//2+9),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (140,140,140), 1)

                else:
                    flick.prev_y = None   # reset on hand loss
                    if drag.dragging:     # safety — release if hand disappears
                        pyautogui.mouseUp()
                        drag.dragging      = False
                        drag.pinch_start_t = None
                        print("🤏  Drag RELEASED (hand lost)")
                    cv2.putText(frame, "No hand detected",
                        (w//2 - 90, h//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (60,60,200), 2)

                cv2.imshow("Gesture Mouse", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
    finally:
        if drag.dragging:
            pyautogui.mouseUp()
            drag.dragging = False
        cap.release()
        cv2.destroyAllWindows()
        print("👋  Stopped.")

if __name__ == "__main__":
    main()
