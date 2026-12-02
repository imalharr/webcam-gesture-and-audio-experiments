"""
Gesture Window Switcher
=======================
  🖐  Open Palm → Next window (Alt+Tab)
  ✊  Fist      → Prev window (Alt+Shift+Tab)

Requirements:
  pip install opencv-python mediapipe==0.10.14 pyautogui
"""

import cv2
import mediapipe as mp
import pyautogui
import time

# ── Config ────────────────────────────────────────────────────────────────────
COOLDOWN     = 1.0   # seconds between actions
SHOW_PREVIEW = True  # set False to run fully in background
HOLD_FRAMES  = 2     # frames gesture must be held before triggering
# ─────────────────────────────────────────────────────────────────────────────

mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils

def get_landmarks(hand_landmarks, img_w, img_h):
    return {
        i: (int(lm.x * img_w), int(lm.y * img_h))
        for i, lm in enumerate(hand_landmarks.landmark)
    }

def fingers_up(lm):
    tips  = [4, 8, 12, 16, 20]
    bases = [2, 6, 10, 14, 18]
    up = []
    up.append(lm[tips[0]][0] < lm[bases[0]][0])  # thumb
    for t, b in zip(tips[1:], bases[1:]):
        up.append(lm[t][1] < lm[b][1])
    return up

def classify_gesture(lm):
    up = fingers_up(lm)
    if all(up):
        return "OPEN_PALM"
    if not any(up):
        return "FIST"
    return "OTHER"

def perform_action(action):
    print(f"[ACTION] {action}")
    if action == "OPEN_PALM":
        pyautogui.hotkey("alt", "tab")
    elif action == "FIST":
        pyautogui.hotkey("alt", "shift", "tab")

def run():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Could not open webcam.")
        return

    hands = mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7,
    )

    last_action_time = 0
    gesture_counter  = {}   # tracks how many frames each gesture has been held

    print("✅ Running. Show gestures to the camera.")
    print("   🖐 Open Palm = Alt+Tab  |  ✊ Fist = Alt+Shift+Tab")
    print("   Press Q to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame   = cv2.flip(frame, 1)
        h, w    = frame.shape[:2]
        rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        gesture = "NONE"

        if results.multi_hand_landmarks:
            hl      = results.multi_hand_landmarks[0]
            lm      = get_landmarks(hl, w, h)
            gesture = classify_gesture(lm)

            if SHOW_PREVIEW:
                mp_draw.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)
                cv2.putText(frame, gesture, (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)

        # Count how many consecutive frames this gesture has been held
        if gesture in ("OPEN_PALM", "FIST"):
            gesture_counter[gesture] = gesture_counter.get(gesture, 0) + 1
        else:
            gesture_counter = {}  # reset on no/other gesture

        # Trigger only after gesture is held for HOLD_FRAMES and cooldown passed
        now = time.time()
        if now - last_action_time > COOLDOWN:
            for g, count in gesture_counter.items():
                if count == HOLD_FRAMES:
                    perform_action(g)
                    last_action_time = now
                    gesture_counter  = {}
                    break

        if SHOW_PREVIEW:
            cv2.imshow("Gesture Window Switcher  [Q to quit]", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    print("👋 Stopped.")

if __name__ == "__main__":
    run()
