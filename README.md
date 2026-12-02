# Webcam Gesture & Audio Experiments

A collection of three focused Python prototypes exploring real-time computer vision, desktop automation, and webcam-driven audio synthesis using OpenCV, MediaPipe, PyAutoGUI, SoundDevice, and Eel.

## Repository Structure

```text
.
├── gesturecontrol/
│   ├── gesture_mouse.py          # Webcam hand-tracking mouse (flick click & pinch-drag)
│   ├── hand_landmarker.task      # Pre-bundled MediaPipe float16 hand landmarker model (~7.5 MB)
│   └── requirements.txt
├── Harmonium_LidSensor/
│   ├── finale.py                 # Webcam brightness-delta bellows & 7-harmonic reed synth
│   ├── requirements.txt
│   └── web/
│       └── index.html            # Eel web dashboard (air meter, sliders, 13-key visualizer)
└── swipe to change tab/
    ├── gest.py                   # Open-palm / fist gesture window switcher
    └── requirements.txt
```

---

## 1. Gesture Mouse Controller (`gesturecontrol/`)

A hands-free webcam mouse controller built on the **MediaPipe Tasks API** (`mediapipe>=0.10`), OpenCV, and PyAutoGUI. It tracks the index fingertip inside a central active camera zone, smooths cursor motion, snapshots click coordinates at flick onset so downward motion does not pull clicks off-target, and supports pinch-and-hold drag with hysteresis release.

### Features & Controls

| Input / Gesture | Action / Behavior |
|---|---|
| Index fingertip inside active zone (`MOVE_ZONE = 0.75`) | Moves the mouse cursor with exponential smoothing (`SMOOTHING = 0.18`) |
| Quick downward index-finger flick (`FLICK_VEL_THRESHOLD = 0.022`) | Left click at the cursor position snapshotted at flick onset |
| Two downward flicks within `0.45s` (`DOUBLE_CLICK_WINDOW`) | Double-click at the first flick's snapshotted position |
| Pinch index + thumb (`< 0.052` normalized) and hold `0.30s` | Starts click-and-drag (`mouseDown`); suppresses flick clicks while dragging |
| Open fingers past release threshold (`> 0.075`) or remove hand | Releases drag (`mouseUp`) cleanly; also releases on exit/`KeyboardInterrupt` |
| `Q` key (in preview window) | Exits cleanly and releases webcam/OpenCV resources |

### Dependencies & Setup

Requires Python 3 and a webcam. `hand_landmarker.task` is bundled alongside `gesture_mouse.py` for offline use (and auto-downloaded if removed).

```powershell
cd gesturecontrol
pip install -r requirements.txt
python gesture_mouse.py
```

Packages (`gesturecontrol/requirements.txt`): `opencv-python`, `mediapipe>=0.10`, `pyautogui`.

---

## 2. Harmonium Lid Sensor (`Harmonium_LidSensor/`)

A virtual harmonium where ambient webcam brightness changes—such as moving a laptop lid or waving a hand near the camera—pump air into a simulated bellows reservoir (`0.0`–`1.0`) feeding a real-time 44.1 kHz mono 7-harmonic reed synthesizer with `tanh` saturation, a 1-second feedback delay reverb, and an Eel web UI.

### Features & Architecture

- **Webcam Bellows (`cv2.VideoCapture(0)`)**: Computes frame-to-frame grayscale mean brightness deltas; deltas `> 0.3` pump the `reservoir` scaled by `sens_mult`, while a continuous `-0.008` bleed per ~10 ms tick simulates natural bellows decay.
- **Additive Reed Synthesizer (`sounddevice` @ `44100` Hz, `512`-frame blocks)**: Renders up to 7 harmonics (`HARMONICS`) gated by smoothed air pressure, waveshaped via `np.tanh`, and routed through a 1-second circular delay buffer.
- **Eel Web Dashboard (`http://localhost:8080`)**: Displays the live air pressure bar, `Volume` (`0.0`–`2.0`, default `0.8`), `Reverb` (`0.0`–`0.9`, default `0.3`), and `Sensitivity` (`0.1`–`5.0`, default `0.65`) sliders, plus a 13-key visual keyboard highlight (`a`–`k` white, `w, e, t, y, u` black) when the browser window is focused.

### Controls & Keybindings

- **Playable Notes (23 QWERTY keys, relative to C4 = `261.63 Hz`)**:
  - Lower row (`z`, `x`, `c`, `v`, `b`, `n`, `m`): `0.5x` – `0.93x`
  - Middle row (`a`, `s`, `d`, `f`, `g`, `h`, `j`, `k`): `1.0x` – `2.0x`
  - Upper row (`q`, `w`, `e`, `r`, `t`, `y`, `u`, `i`): `2.12x` – `4.0x`
- **Pitch / Scale Offset**:
  - `[` — Pitch down (`scale_offset *= 0.99`)
  - `]` — Pitch up (`scale_offset *= 1.01`)
  - `Backspace` — Reset pitch offset to `1.0`

### Dependencies & Setup

```powershell
cd Harmonium_LidSensor
pip install -r requirements.txt
python finale.py
```

Packages (`Harmonium_LidSensor/requirements.txt`): `numpy`, `sounddevice`, `keyboard`, `opencv-python`, `eel`.

> **Notes:**
> - Requires an active webcam (`VideoCapture(0)`) and audio output device.
> - Opens the dashboard in your browser at `http://localhost:8080` (`port=8080`, `mode='user'`).
> - Uses global keyboard hooks via the `keyboard` package; on Linux or macOS, elevated/accessibility permissions may be required.

---

## 3. Gesture Window Switcher (`swipe to change tab/`)

A lightweight webcam gesture utility that switches between open desktop windows using `Alt+Tab` and `Alt+Shift+Tab` via the **MediaPipe Legacy Solutions API** (`mp.solutions.hands`).

### Features & Controls

| Gesture | Keybinding Sent | Behavior |
|---|---|---|
| Open Palm (all 5 fingers extended) | `Alt+Tab` | Switch to next window |
| Closed Fist (all 5 fingers folded) | `Alt+Shift+Tab` | Switch to previous window |
| `Q` key (when `SHOW_PREVIEW = True`) | — | Quit application |

Configurable constants in `gest.py`:
- `COOLDOWN = 1.0` — Minimum seconds between window-switch triggers
- `HOLD_FRAMES = 2` — Consecutive matching frames required before triggering
- `SHOW_PREVIEW = True` — Set to `False` to run headlessly without the OpenCV preview window

### Dependencies & Setup

> **Python Version Compatibility:** Unlike `gesturecontrol/` (which uses the modern `mediapipe.tasks` API on `mediapipe>=0.10`), `swipe to change tab/gest.py` uses `mp.solutions.hands` from **`mediapipe==0.10.14`**. MediaPipe `0.10.14` supports **Python 3.8–3.12** (pre-built wheels are not available for Python 3.13/3.14+).

```powershell
cd "swipe to change tab"
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python gest.py
```

Packages (`swipe to change tab/requirements.txt`): `mediapipe==0.10.14`, `opencv-python`, `pyautogui`.
