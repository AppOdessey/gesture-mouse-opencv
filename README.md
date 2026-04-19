# Gesture Mouse 🖱️✋

Control your mouse cursor entirely with hand gestures using your webcam.  
Built with Python, MediaPipe, and OpenCV — no extra hardware needed.

---

## Table of contents

1. [How it works — big picture](#how-it-works--big-picture)
2. [Project files](#project-files)
3. [Quick start](#quick-start)
4. [Code walkthrough — check_setup.py](#code-walkthrough--check_setuppy)
5. [Code walkthrough — gesture_mouse.py](#code-walkthrough--gesture_mousepy)
6. [Gesture reference](#gesture-reference)
7. [Configuration knobs](#configuration-knobs)
8. [Known limitations and things to refine](#known-limitations-and-things-to-refine)
9. [Planned future features](#planned-future-features)
10. [Troubleshooting](#troubleshooting)

---

## How it works — big picture

```
Webcam frame
     │
     ▼
cv2.flip()          ← mirror so movement feels natural (like a mirror)
     │
     ▼
MediaPipe Tasks API ← runs a neural net (hand_landmarker.task model)
     │               detects 21 key points (landmarks) on the hand
     ▼
Landmark positions  ← normalised x/y coordinates, each in range [0.0 – 1.0]
     │
     ├── Index tip (#8)   →  map to screen coords  →  pyautogui.moveTo()
     │
     ├── Thumb+Index dist →  if < threshold         →  pyautogui.click()
     │
     └── Thumb+Middle dist→  if < threshold         →  pyautogui.mouseDown()
                                                        (held until released)
```

The 21 hand landmarks MediaPipe detects look like this:

```
                    8   (index tip)
                    |
        12          7
        |           |
4  ─── 3    11      6
|       |    |      |
│       2   10      5 ──────── 0 (wrist)
│       |    |      |
│       1    9     17 ─ 18 ─ 19 ─ 20
│       |    |      |
└───────0────┘      └── palm base
```

Landmarks used in this project: **4** (thumb tip), **8** (index tip), **12** (middle tip).

---

## Project files

```
Hand Mouse/
│
├── check_setup.py          ← run this FIRST — installs deps, downloads model,
│                             tests camera, opens live preview
│
├── gesture_mouse.py        ← the actual gesture controller — run this second
│
└── hand_landmarker.task    ← MediaPipe neural net model (~8 MB)
                              auto-downloaded by check_setup.py on first run
```

---

## Quick start

### Step 1 — Install Python packages

```bash
pip install opencv-python mediapipe pyautogui numpy
```

### Step 2 — Run the checker

```bash
python check_setup.py
```

This will:
- Confirm all packages are installed
- Download `hand_landmarker.task` (~8 MB, only once)
- Detect your camera
- Open a live preview so you can confirm hand detection works
- Print your camera index and screen resolution for reference

### Step 3 — Run the gesture controller

```bash
python gesture_mouse.py
```

A preview window opens showing your webcam with the hand skeleton overlaid.  
**Move your index finger to move the cursor.**  
Press **Q** in the preview window to quit cleanly.

> **Emergency stop:** Move the mouse cursor to the absolute top-left corner  
> of your screen — PyAutoGUI's failsafe will kill the script instantly.

---

## Code walkthrough — check_setup.py

### Block 1 — Python version check (lines 1–20)
```python
major, minor = sys.version_info[:2]
```
Checks that Python 3.8 or newer is installed. Older versions are not supported by MediaPipe.

---

### Block 2 — Package detection and auto-install (lines 22–50)
```python
REQUIRED = { "cv2": "opencv-python", "mediapipe": "mediapipe", ... }
for module, pkg in REQUIRED.items():
    try: __import__(module)
    except ImportError: missing.append(pkg)
```
Tries importing each dependency. If any are missing, offers to install them automatically with `pip`. You can also install manually with the printed command.

---

### Block 3 — MediaPipe Tasks API availability check (lines 52–65)
```python
from mediapipe.tasks.python import vision
from mediapipe.tasks        import python as mp_python
```
MediaPipe 0.10+ replaced the old `mp.solutions` API with a Tasks API. This block confirms the new API is accessible. If this fails, `pip install --upgrade mediapipe` is the fix.

---

### Block 4 — Model download (lines 67–85)
```python
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/..."
urllib.request.urlretrieve(MODEL_URL, MODEL_FILE)
```
The Tasks API needs a pre-trained model file (`hand_landmarker.task`). This block downloads it from Google's servers if it isn't already present in the current folder. Download is ~8 MB and only happens once.

---

### Block 5 — Camera probe (lines 87–105)
```python
for idx in range(3):
    cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
```
Loops through camera indices 0, 1, 2 and tries to open each one. `cv2.CAP_DSHOW` is the Windows DirectShow backend — faster and more reliable than the default on Windows. Prints every working camera with its resolution.

---

### Block 6 — Live detection preview (lines 107–160)
```python
with vision.HandLandmarker.create_from_options(options) as detector:
    result = detector.detect_for_video(mp_img, ts_ms)
```
Opens the camera and runs the hand landmarker on each frame. Draws the hand skeleton using OpenCV directly (no MediaPipe drawing utilities — those were also removed in 0.10+). The index tip (#8) is highlighted in green. Shows a running count of how many frames a hand was detected.

---

### Block 7 — Summary (lines 162–175)
Prints camera index, screen size, and detection count. If detection count is 0, suggests checking lighting before continuing.

---

## Code walkthrough — gesture_mouse.py

### Block 1 — Imports and model auto-download (lines 1–30)
```python
from mediapipe.tasks.python import vision
if not os.path.exists(MODEL_FILE):
    urllib.request.urlretrieve(MODEL_URL, MODEL_FILE)
```
Same Tasks API imports as the checker. Also auto-downloads the model if someone runs `gesture_mouse.py` directly without running the checker first.

---

### Block 2 — CONFIG section (lines 32–55)
```python
CAMERA_INDEX   = 0
MARGIN_L       = 0.10
SMOOTH         = 0.25
CLICK_THRESH   = 0.042
HOLD_THRESH    = 0.046
CLICK_COOLDOWN = 0.35
```
All tunable parameters live here — nothing is hardcoded deeper in the script. See [Configuration knobs](#configuration-knobs) for what each does.

---

### Block 3 — Hand connections list (lines 57–65)
```python
CONNECTIONS = [(0,1),(1,2),(2,3),(3,4), ...]
```
Defines which landmark pairs to connect when drawing the skeleton. This is the same connectivity that MediaPipe's built-in drawing utils used, but reproduced here manually since those utilities no longer exist in 0.10+.

---

### Block 4 — Helper: `dist()` (lines 67–69)
```python
def dist(a, b):
    return float(np.hypot(a.x - b.x, a.y - b.y))
```
Euclidean distance between two landmarks in normalised space (0.0–1.0). Used to measure how close two fingertips are. The result is scale-independent — it works the same regardless of how far your hand is from the camera, because MediaPipe normalises coordinates to the frame dimensions.

---

### Block 5 — Helper: `to_screen()` (lines 71–80)
```python
def to_screen(nx, ny, sw, sh):
    cx = max(MARGIN_L, min(1 - MARGIN_R, nx))
    sx = (cx - MARGIN_L) / (1 - MARGIN_L - MARGIN_R)
    return int(sx * sw), int(sy * sh)
```
Maps a normalised camera coordinate to screen pixels in two steps:

1. **Clamp to active zone** — ignores the outer margin of the camera frame so you don't need to move your hand to the extreme edges of the camera view to reach screen corners.
2. **Re-scale** — stretches the remaining zone to fill the full screen.

This is what makes cursor travel feel comfortable. Without it, you'd need to move your hand outside the frame to reach screen corners.

---

### Block 6 — Helper: `draw_hand()` (lines 82–90)
```python
def draw_hand(frame, lms, iw, ih):
    pts = [(int(lm.x * iw), int(lm.y * ih)) for lm in lms]
    for a, b in CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (80, 200, 120), 1)
```
Converts normalised landmarks to pixel coordinates and draws the hand skeleton manually with OpenCV. Fingertips (#4, #8, #12) are drawn larger and brighter so you can easily see the three gesture points.

---

### Block 7 — Helper: `draw_pinch()` (lines 92–99)
Draws a line between two fingertips and a label when a gesture is active. Used to give visual feedback in the preview window — green for click, blue for hold, dim lines when no gesture.

---

### Block 8 — Helper: `draw_hud()` (lines 101–115)
Draws the status bar at the top of the preview window. Shows the current mode (`MOVE cursor`, `LEFT CLICK`, `CLICK & HOLD`, `No hand`) and FPS. Also draws a grey rectangle showing the active gesture zone boundary.

---

### Block 9 — `run()`: Camera and detector setup (lines 117–140)
```python
options = vision.HandLandmarkerOptions(
    running_mode=vision.RunningMode.VIDEO, ...)
cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
```
Creates the MediaPipe detector in `VIDEO` mode, which means it expects timestamps and optimises for consecutive frames (unlike `IMAGE` mode which treats every frame as independent). Sets camera resolution and FPS target.

---

### Block 10 — `run()`: Main frame loop (lines 142–200)
```python
while cap.isOpened():
    ok, frame = cap.read()
    frame = cv2.flip(frame, 1)
    mp_img  = mp.Image(image_format=mp.ImageFormat.SRGB, data=...)
    ts_ms   = int((now - start_time) * 1000)
    result  = detector.detect_for_video(mp_img, ts_ms)
```
Reads one frame, flips it horizontally (mirroring), converts it to a MediaPipe `Image` object (the Tasks API requires this wrapper), and runs detection. The timestamp in milliseconds is required by `VIDEO` mode — it uses it to maintain tracking continuity across frames.

---

### Block 11 — `run()`: Cursor smoothing (lines 202–206)
```python
smooth_x = int(smooth_x + SMOOTH * (raw_sx - smooth_x))
smooth_y = int(smooth_y + SMOOTH * (raw_sy - smooth_y))
```
**Exponential moving average.** Each frame, the cursor moves only a fraction (`SMOOTH`) of the distance toward the raw detected position. This prevents jitter from small hand tremors. Lower values = smoother but slower. Higher values = snappier but jittery.

---

### Block 12 — `run()`: Gesture logic (lines 208–240)
```python
if hold_active:     pyautogui.mouseDown()
elif click_active:  pyautogui.click()
else:               pyautogui.moveTo()
```
Priority order: **hold > click > move**. This prevents click from firing mid-drag.

The click has a debounce timer (`CLICK_COOLDOWN`) so a single pinch doesn't register as multiple rapid clicks. The hold state is tracked with the `holding` boolean so `mouseUp()` is called exactly once when the gesture ends (or when the hand leaves the frame).

---

## Gesture reference

| Gesture | Landmarks involved | What triggers it | Mouse action |
|---|---|---|---|
| Index finger up | Landmark #8 position | Default (any frame with a hand) | Move cursor |
| Index + Thumb pinch | #8 and #4 distance | `dist < CLICK_THRESH` (0.042) | Left click |
| Thumb + Middle pinch | #4 and #12 distance | `dist < HOLD_THRESH` (0.046) | Click and hold (drag) |

> Tip: watch the `click dist` and `hold dist` readouts at the bottom of  
> the preview window. Pinch your fingers and watch the number drop. Set  
> your thresholds just above the distance you see when pinching comfortably.

---

## Configuration knobs

All settings are at the top of `gesture_mouse.py`. No need to touch anything else.

| Setting | Default | What it does |
|---|---|---|
| `CAMERA_INDEX` | `0` | Which camera to use. Change to `1` or `2` if check_setup found a different index. |
| `MARGIN_L/R/T/B` | `0.10` | Dead zone on each edge of the camera frame. Increase to require less hand travel. |
| `SMOOTH` | `0.25` | Cursor smoothing factor. Lower = smoother but laggy. Higher = responsive but jittery. |
| `CLICK_THRESH` | `0.042` | Pinch distance for index+thumb click. Raise if clicks fire accidentally, lower if they don't trigger. |
| `HOLD_THRESH` | `0.046` | Pinch distance for thumb+middle hold. Same logic as click threshold. |
| `CLICK_COOLDOWN` | `0.35` | Minimum seconds between clicks. Prevents double-firing. |
| `SHOW_PREVIEW` | `True` | Set to `False` to hide the camera window (slightly lower CPU use). |
| `SHOW_FPS` | `True` | Toggle FPS display in preview window. |

---

## Known limitations and things to refine

### 1. Cursor jitter on slow movement
**What's happening:** When the hand is nearly still, tiny tremors in finger position cause small erratic cursor movements.  
**How to fix:** Increase `SMOOTH` to `0.18`–`0.20`, or add a dead-zone: if the raw position delta is below a threshold (e.g. 5px), don't move the cursor at all.

---

### 2. Click fires when starting to drag
**What's happening:** The gesture priority is hold > click, but there's a brief moment while the thumb-middle distance is closing where the thumb-index distance also crosses the click threshold.  
**How to fix:** Add a short delay (50–80 ms) before registering a click, and cancel it if a hold gesture is detected in that window.

---

### 3. Thresholds don't adapt to hand size or distance
**What's happening:** `CLICK_THRESH` and `HOLD_THRESH` are fixed normalised distances. A large hand or a hand very close to the camera will read differently than a small hand far away.  
**How to fix:** Calibrate thresholds at startup — ask the user to do a reference pinch and measure the distance dynamically, then set thresholds as a percentage of their personal pinch range.

---

### 4. Single camera mode only
**What's happening:** Only one camera index is used. On systems with multiple cameras (built-in + USB), switching requires editing the config.  
**How to fix:** Add a camera picker to the preview window (press `C` to cycle through available indices).

---

### 5. No right-click gesture
**What's happening:** Only left click is implemented.  
**How to fix:** Add a ring-finger + thumb pinch gesture (`landmark_dist(thumb, ring_tip) < threshold`) mapped to `pyautogui.rightClick()`.

---

### 6. Preview window must stay focused for Q to quit
**What's happening:** `cv2.waitKey()` only captures keypresses when the OpenCV window is focused.  
**How to fix:** Use a separate thread with `pynput` to listen for a global hotkey (e.g. `Ctrl+Shift+G`) to stop the script regardless of which window is focused.

---

### 7. High CPU usage in idle
**What's happening:** The loop runs at full camera speed (~30 fps) even when no hand is present.  
**How to fix:** Use frame skipping — only run the MediaPipe detector every 2nd or 3rd frame, and interpolate cursor position in between.

---

### 8. No scroll gesture
**What's happening:** Scrolling is not implemented — the entire scroll wheel interaction is missing.  
**How to fix:** Detect when the hand is closed (all fingertips close to the palm) and map vertical hand movement to `pyautogui.scroll()`.

---

## Planned future features

### Right click
Gesture: ring finger + thumb pinch (landmark #4 + #16).  
Maps to: `pyautogui.rightClick()`.

---

### Scroll wheel
Gesture: closed fist, move hand up/down.  
Detection: all fingertip-to-wrist distances below a threshold = fist.  
Maps to: `pyautogui.scroll(amount)` proportional to vertical velocity.

---

### Double click
Gesture: two quick index+thumb pinches within 400 ms.  
Needs: timestamp tracking for the second pinch within the cooldown window.

---

### System tray icon + global hotkey
A tray icon (via `pystray`) lets you pause/resume gesture control without hunting for the terminal window. A global hotkey via `pynput` enables this even when the OpenCV window is not in focus.

---

### Calibration wizard
At startup, guide the user through three reference poses:
- Flat open hand (baseline)
- Full pinch (minimum distance)
- Comfortable pinch (click trigger point)

Then compute `CLICK_THRESH` and `HOLD_THRESH` automatically for that hand size and camera distance.

---

### Multi-monitor support
`pyautogui.size()` returns the total virtual desktop size on most setups, but cursor mapping across monitors with different DPI needs explicit handling. Use `screeninfo` library to enumerate monitors and map the active zone to a specific one.

---

### Platform-independent version
Replace the two Windows-specific pieces:
- `cv2.CAP_DSHOW` → auto-detect backend per OS (`cv2.CAP_AVFOUNDATION` on macOS, default on Linux)
- `pyautogui` → `pynput` for mouse control (more reliable cross-platform, no FAILSAFE quirks on macOS)

Everything else (MediaPipe, OpenCV frame processing, gesture logic) already runs unchanged on macOS and Linux.

---

### Gesture recording and custom mapping
Let users define their own gestures by recording a sequence of landmark positions, then bind them to keyboard shortcuts or application actions. Store gesture definitions in a JSON config file.

---

### Finger count detection (mode switching)
Show a different number of fingers to switch modes:
- 1 finger = cursor mode (current)
- 2 fingers = scroll mode
- 3 fingers = presentation mode (bigger click zones, slower cursor)
- Fist = pause gesture control entirely

---

## Troubleshooting

| Error | Cause | Fix |
|---|---|---|
| `AttributeError: module 'mediapipe' has no attribute 'solutions'` | MediaPipe 0.10+ removed the old API | Use the current scripts — they use the Tasks API |
| `No module named 'mediapipe.python'` | Same as above | Use the current scripts |
| `hand_landmarker.task not found` | Model not downloaded | Run `check_setup.py` first, or check internet connection |
| Camera opens but no hand detected | Poor lighting or hand too far | Add light source in front of you; keep hand 30–60 cm from camera |
| Cursor won't move to screen edges | Active zone margins too large | Reduce `MARGIN_L/R/T/B` toward `0.05` |
| Clicks fire constantly | `CLICK_THRESH` too high | Lower `CLICK_THRESH` to `0.030`–`0.035` |
| Clicks never fire | `CLICK_THRESH` too low | Raise `CLICK_THRESH` to `0.050`–`0.060` |
| Cursor too jittery | `SMOOTH` too high | Lower `SMOOTH` to `0.12`–`0.15` |
| Cursor too sluggish | `SMOOTH` too low | Raise `SMOOTH` to `0.35`–`0.45` |
| `pyautogui.FailSafeException` | Mouse hit top-left corner | This is intentional — restart `gesture_mouse.py` |

---

## Dependencies

| Package | Version tested | Purpose |
|---|---|---|
| `mediapipe` | 0.10.x | Hand landmark detection (neural net) |
| `opencv-python` | 4.x | Camera access, frame display, drawing |
| `pyautogui` | 0.9.x | Mouse movement and click simulation |
| `numpy` | 1.x / 2.x | Distance calculations |

Install all at once:
```bash
pip install opencv-python mediapipe pyautogui numpy
```
