"""
check_setup.py  —  Verify environment for gesture_mouse.py
-----------------------------------------------------------
Works with mediapipe 0.10+ (Tasks API).
Run this first, then run gesture_mouse.py.

    python check_setup.py
"""

import sys, subprocess, os, urllib.request

# ── 1. Python version ──────────────────────────────────────
print("=" * 55)
print("  Gesture Mouse — Setup Checker")
print("=" * 55)

major, minor = sys.version_info[:2]
print(f"\n[Python] {sys.version.split()[0]}")
if (major, minor) < (3, 8):
    print("  ✗  Python 3.8+ required.")
    sys.exit(1)
print("  ✓  Python version OK")

# ── 2. Packages ────────────────────────────────────────────
REQUIRED = {
    "cv2":       "opencv-python",
    "mediapipe": "mediapipe",
    "pyautogui": "pyautogui",
    "numpy":     "numpy",
}

print("\n[Packages]")
missing = []
for module, pkg in REQUIRED.items():
    try:
        __import__(module)
        print(f"  ✓  {pkg}")
    except ImportError:
        print(f"  ✗  {pkg}  <- NOT installed")
        missing.append(pkg)

if missing:
    ans = input(f"\n  Install now? ({', '.join(missing)}) [y/n]: ").strip().lower()
    if ans == "y":
        subprocess.check_call([sys.executable, "-m", "pip", "install"] + missing)
        print("  ✓  Done — re-run this script to continue.")
    else:
        print(f"  Run:  pip install {' '.join(missing)}")
    sys.exit(0)

# ── 3. mediapipe version & Tasks API check ─────────────────
import mediapipe as mp
print(f"\n[mediapipe] version {mp.__version__}")

try:
    from mediapipe.tasks.python        import vision
    from mediapipe.tasks               import python as mp_python
    print("  ✓  Tasks API available")
except ImportError as e:
    print(f"  ✗  Tasks API not found: {e}")
    print("     Try:  pip install --upgrade mediapipe")
    sys.exit(1)

# ── 4. Model download ──────────────────────────────────────
MODEL_FILE = "hand_landmarker.task"
MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

print(f"\n[Model]  {MODEL_FILE}")
if os.path.exists(MODEL_FILE):
    size_mb = os.path.getsize(MODEL_FILE) / 1_048_576
    print(f"  ✓  Already downloaded ({size_mb:.1f} MB)")
else:
    print("  Downloading (~8 MB) …", end="", flush=True)
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_FILE)
        print(f"  done ({os.path.getsize(MODEL_FILE)/1_048_576:.1f} MB)")
    except Exception as e:
        print(f"\n  ✗  Download failed: {e}")
        print("  Place hand_landmarker.task in this folder manually.")
        sys.exit(1)

# ── 5. Screen ──────────────────────────────────────────────
import pyautogui
screen_w, screen_h = pyautogui.size()
print(f"\n[Screen]  {screen_w} x {screen_h}  ✓")

# ── 6. Camera probe ────────────────────────────────────────
import cv2
print("\n[Camera]  Probing indices 0-2 …")
working = []
for idx in range(3):
    cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
    if cap.isOpened():
        ok, frame = cap.read()
        if ok and frame is not None:
            h, w = frame.shape[:2]
            print(f"  ✓  index {idx}  ({w}x{h})")
            working.append(idx)
    cap.release()

if not working:
    print("  ✗  No camera found.")
    sys.exit(1)

preferred = working[0]

# ── 7. Live test (Tasks API) ───────────────────────────────
print(f"\n[Live test]  Camera {preferred} — show your hand, press Q to quit\n")

import numpy as np, time

CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17),
]

def draw_hand(frame, lms, iw, ih):
    pts = [(int(lm.x * iw), int(lm.y * ih)) for lm in lms]
    for a, b in CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (80, 200, 120), 1)
    for i, p in enumerate(pts):
        col = (0, 220, 120) if i in (4, 8, 12) else (255, 255, 255)
        cv2.circle(frame, p, 5 if i in (4, 8, 12) else 3, col, -1)

options = vision.HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=MODEL_FILE),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.6,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)

cap = cv2.VideoCapture(preferred, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

detections = 0
start = time.time()

with vision.HandLandmarker.create_from_options(options) as detector:
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        ih, iw = frame.shape[:2]

        mp_img  = mp.Image(image_format=mp.ImageFormat.SRGB,
                           data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        ts_ms   = int((time.time() - start) * 1000)
        result  = detector.detect_for_video(mp_img, ts_ms)

        status, color = "No hand detected", (80, 80, 200)
        if result.hand_landmarks:
            detections += 1
            draw_hand(frame, result.hand_landmarks[0], iw, ih)
            status, color = f"Hand detected  count: {detections}", (30, 200, 30)

        cv2.rectangle(frame, (0, 0), (640, 38), (15, 15, 15), -1)
        cv2.putText(frame, status,          (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
        cv2.putText(frame, "Q to quit",    (530, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150,150,150), 1)
        cv2.imshow("Gesture Mouse — Setup Check", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()

# ── 8. Summary ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("  Setup check complete")
print("=" * 55)
print(f"  Camera index  :  {preferred}")
print(f"  Screen        :  {screen_w}x{screen_h}")
print(f"  Detections    :  {detections}")
print()
if detections > 0:
    print("  ✓  All good — run gesture_mouse.py!")
else:
    print("  ⚠  No hand detected — try better lighting.")
print()
