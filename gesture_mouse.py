"""
gesture_mouse.py  —  Hand-gesture mouse control 
-----------------------------------------------------------------
Gestures
  Index finger up          ->  Move cursor
  Index + Thumb pinch      ->  Left click
  Thumb + Middle pinch     ->  Click-and-hold  (drag / resize)

Requires: opencv-python  mediapipe  pyautogui  numpy
  pip install opencv-python mediapipe pyautogui numpy

Run check_setup.py first — it downloads the required model file.
"""

import cv2, numpy as np, pyautogui, time, os, urllib.request
import mediapipe as mp
from mediapipe.tasks        import python as mp_python
from mediapipe.tasks.python import vision

# ── Model ─────────────────────────────────────────────────────
MODEL_FILE = "hand_landmarker.task"
MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

if not os.path.exists(MODEL_FILE):
    print("Downloading hand landmarker model (~8 MB) …", end="", flush=True)
    urllib.request.urlretrieve(MODEL_URL, MODEL_FILE)
    print(" done.")

# ── CONFIG ─────────────────────────────────────────────────────
CAMERA_INDEX   = 0       # change if check_setup.py found a different index
CAM_W, CAM_H   = 640, 480

# Active zone margins (fractions of frame).
# Shrink these to make the cursor travel farther per cm of hand movement.
MARGIN_L = 0.10
MARGIN_R = 0.10
MARGIN_T = 0.10
MARGIN_B = 0.10

SMOOTH         = 0.25    # 0 = frozen … 1 = raw  (0.15-0.30 feels natural)
CLICK_THRESH   = 0.042   # normalised dist: index+thumb  -> left click
HOLD_THRESH    = 0.046   # normalised dist: thumb+middle -> click & hold
CLICK_COOLDOWN = 0.35    # seconds between clicks (debounce)

SHOW_PREVIEW   = True
SHOW_FPS       = True

pyautogui.FAILSAFE = True   # slam mouse to top-left to kill script
pyautogui.PAUSE    = 0

# ── Landmark indices ───────────────────────────────────────────
THUMB_TIP  = 4
INDEX_TIP  = 8
MIDDLE_TIP = 12

CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17),
]

# ── Helpers ────────────────────────────────────────────────────

def dist(a, b):
    return float(np.hypot(a.x - b.x, a.y - b.y))


def to_screen(nx, ny, sw, sh):
    """Map normalised camera coord (inside active zone) to screen pixels."""
    cx = max(MARGIN_L, min(1 - MARGIN_R, nx))
    cy = max(MARGIN_T, min(1 - MARGIN_B, ny))
    sx = (cx - MARGIN_L) / (1 - MARGIN_L - MARGIN_R)
    sy = (cy - MARGIN_T) / (1 - MARGIN_T - MARGIN_B)
    return int(sx * sw), int(sy * sh)


def pt(lm, iw, ih):
    return (int(lm.x * iw), int(lm.y * ih))


def draw_hand(frame, lms, iw, ih):
    """Draw skeleton manually — no mediapipe drawing_utils needed."""
    pts = [(int(lm.x * iw), int(lm.y * ih)) for lm in lms]
    for a, b in CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (80, 200, 120), 1)
    for i, p in enumerate(pts):
        col = (0, 220, 120) if i in (THUMB_TIP, INDEX_TIP, MIDDLE_TIP) else (220, 220, 220)
        cv2.circle(frame, p, 6 if i in (THUMB_TIP, INDEX_TIP, MIDDLE_TIP) else 3, col, -1)


def draw_pinch(frame, p1, p2, color, label, active):
    cv2.line(frame, p1, p2, color, 2 if active else 1)
    mid = ((p1[0]+p2[0])//2, (p1[1]+p2[1])//2)
    cv2.circle(frame, mid, 5 if active else 2, color, -1)
    if active and label:
        cv2.putText(frame, label, (mid[0]+8, mid[1]-6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)


def draw_hud(frame, mode, fps, iw, ih):
    cv2.rectangle(frame, (0, 0), (iw, 42), (15, 15, 15), -1)
    LABELS = {
        "move":  ("MOVE cursor",  (200, 200, 200)),
        "click": ("LEFT CLICK",   ( 60, 210,  60)),
        "hold":  ("CLICK & HOLD", ( 60, 130, 230)),
        "idle":  ("No hand",      (150, 150, 150)),
    }
    label, color = LABELS.get(mode, ("", (180,180,180)))
    cv2.putText(frame, f"Mode: {label}", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2)
    if SHOW_FPS:
        cv2.putText(frame, f"{fps:.0f} fps", (iw-80, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.60, (120,120,120), 1)
    # Active zone border
    cv2.rectangle(frame,
        (int(MARGIN_L*iw), int(MARGIN_T*ih)),
        (int((1-MARGIN_R)*iw), int((1-MARGIN_B)*ih)),
        (80, 80, 80), 1)


# ── Main ───────────────────────────────────────────────────────

def run():
    sw, sh = pyautogui.size()
    print(f"Screen : {sw}x{sh}")
    print("Tip    : move mouse to top-left corner to force-quit (failsafe).")
    print("         Press  Q  in the preview window to stop cleanly.\n")

    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_FILE),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.70,
        min_hand_presence_confidence=0.50,
        min_tracking_confidence=0.55,
    )

    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAM_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
    cap.set(cv2.CAP_PROP_FPS, 30)

    smooth_x = sw // 2
    smooth_y = sh // 2
    holding         = False
    last_click_time = 0.0
    prev_time       = time.time()
    start_time      = prev_time   # for video timestamps

    with vision.HandLandmarker.create_from_options(options) as detector:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                print("Camera lost.")
                break

            frame = cv2.flip(frame, 1)
            ih, iw = frame.shape[:2]

            now       = time.time()
            fps       = 1.0 / max(now - prev_time, 1e-9)
            prev_time = now
            ts_ms     = int((now - start_time) * 1000)

            # Run hand detection
            mp_img = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
            )
            result = detector.detect_for_video(mp_img, ts_ms)

            mode = "idle"

            if result.hand_landmarks:
                lms    = result.hand_landmarks[0]
                thumb  = lms[THUMB_TIP]
                index  = lms[INDEX_TIP]
                middle = lms[MIDDLE_TIP]

                draw_hand(frame, lms, iw, ih)

                d_click = dist(thumb, index)
                d_hold  = dist(thumb, middle)

                click_active = d_click < CLICK_THRESH
                hold_active  = d_hold  < HOLD_THRESH

                # Smooth cursor position
                raw_sx, raw_sy = to_screen(index.x, index.y, sw, sh)
                smooth_x = int(smooth_x + SMOOTH * (raw_sx - smooth_x))
                smooth_y = int(smooth_y + SMOOTH * (raw_sy - smooth_y))

                # ── Gesture priority: hold > click > move ─────────
                if hold_active:
                    if not holding:
                        pyautogui.mouseDown(button="left")
                        holding = True
                    pyautogui.moveTo(smooth_x, smooth_y)
                    mode = "hold"
                    draw_pinch(frame, pt(thumb,iw,ih), pt(middle,iw,ih),
                               (60, 130, 230), "HOLD", True)

                elif click_active:
                    if holding:
                        pyautogui.mouseUp(button="left")
                        holding = False
                    pyautogui.moveTo(smooth_x, smooth_y)
                    if (now - last_click_time) > CLICK_COOLDOWN:
                        pyautogui.click(button="left")
                        last_click_time = now
                    mode = "click"
                    draw_pinch(frame, pt(thumb,iw,ih), pt(index,iw,ih),
                               (60, 210, 60), "CLICK", True)

                else:
                    if holding:
                        pyautogui.mouseUp(button="left")
                        holding = False
                    pyautogui.moveTo(smooth_x, smooth_y)
                    mode = "move"
                    draw_pinch(frame, pt(thumb,iw,ih), pt(index,iw,ih),
                               (60, 100, 60), "", False)
                    draw_pinch(frame, pt(thumb,iw,ih), pt(middle,iw,ih),
                               (60, 60, 130), "", False)

                # Distance readout
                cv2.putText(frame, f"click dist: {d_click:.3f}",
                            (10, ih-28), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (130,130,130), 1)
                cv2.putText(frame, f"hold  dist: {d_hold:.3f}",
                            (10, ih-10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (130,130,130), 1)

            else:
                if holding:
                    pyautogui.mouseUp(button="left")
                    holding = False
                mode = "idle"

            if SHOW_PREVIEW:
                draw_hud(frame, mode, fps, iw, ih)
                cv2.imshow("Gesture Mouse  (Q to quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            else:
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    if holding:
        pyautogui.mouseUp(button="left")
    cap.release()
    cv2.destroyAllWindows()
    print("Stopped.")


if __name__ == "__main__":
    run()