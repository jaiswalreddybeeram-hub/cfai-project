"""
╔══════════════════════════════════════════════════════════╗
║         AI INTELLIGENT EXAM PROCTORING SYSTEM            ║
║         CFAI Project  |  Computer Vision + AI            ║
╚══════════════════════════════════════════════════════════╝

Usage:
    python proctoring.py
    python proctoring.py --student "John Doe" --exam "Mid-Term 2025"

Hotkeys (during session):
    F  → Toggle fullscreen
    S  → Manual screenshot
    R  → Reset suspicion score
    Q / ESC → Quit & generate report
"""

import cv2
import numpy as np
import pandas as pd
import time
import threading
import argparse
import os
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from collections import deque
from ultralytics import YOLO
from mediapipe.python.solutions import face_detection as _fd_mod
from mediapipe.python.solutions import face_mesh as _fm_mod

# ─────────────────────────────────────────────
#  ARGS
# ─────────────────────────────────────────────
parser = argparse.ArgumentParser(description="AI Exam Proctoring System")
parser.add_argument("--student", default="Student",      help="Student name")
parser.add_argument("--exam",    default="Examination",  help="Exam / subject name")
args, _ = parser.parse_known_args()

STUDENT_NAME  = args.student
EXAM_NAME     = args.exam
SESSION_START = time.time()

# ─────────────────────────────────────────────
#  MODELS
# ─────────────────────────────────────────────
face_detector = _fd_mod.FaceDetection(
    model_selection=0,
    min_detection_confidence=0.58
)

face_mesh_det = _fm_mod.FaceMesh(
    max_num_faces=1,
    refine_landmarks=False,      # iris not needed; faster
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

yolo_model = YOLO("yolov8n.pt")

# ─────────────────────────────────────────────
#  WEBCAM  (Windows-native backend = no lag)
# ─────────────────────────────────────────────
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

CAM_W, CAM_H = 640, 480

# ─────────────────────────────────────────────
#  LAYOUT
# ─────────────────────────────────────────────
SIDEBAR_W = 270
TOP_H     = 56
BOT_H     = 42
TOTAL_W   = CAM_W + SIDEBAR_W
TOTAL_H   = TOP_H + CAM_H + BOT_H

# BGR color palette
C_BG      = ( 15,  15,  22)
C_PANEL   = ( 24,  24,  35)
C_LINE    = ( 55,  55,  80)
C_ACCENT  = (  0, 210, 120)   # green
C_WARN    = (  0, 160, 255)   # orange
C_DANGER  = ( 30,  30, 220)   # red
C_BLUE    = (200, 120,  30)   # cyan-ish
C_WHITE   = (240, 240, 240)
C_GRAY    = (110, 110, 140)
C_YELLOW  = (  0, 220, 220)
FONT      = cv2.FONT_HERSHEY_SIMPLEX

# ─────────────────────────────────────────────
#  STATE
# ─────────────────────────────────────────────
suspicion_score  = 0
event_log        = []
last_face_seen   = time.time()
is_fullscreen    = False
prev_time        = time.time()
frame_counter    = 0
attn_pct         = 100.0
attention_frames = 0
total_frames     = 0

# Violation counters shown in sidebar
viol_counts = {
    "Face Missing":    0,
    "Multiple Faces":  0,
    "Looking Left":    0,
    "Looking Right":   0,
    "Looking Down":    0,
    "Head Tilt":       0,
    "Drowsy":          0,
    "Talking":         0,
    "Phone Detected":  0,
    "Book / Notes":    0,
}

# Cooldowns
cooldowns    = {}
COOLDOWN_SEC = 3.0

# Flash overlay state
flash_until = 0.0
flash_msg   = ""
flash_color = C_DANGER

# ─────────────────────────────────────────────
#  HTTP SERVER FOR COMMUNICATION
# ─────────────────────────────────────────────
server_state = {
    "should_stop": False
}

class ProctoringHTTPServer(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        # Silence HTTP request logs to keep terminal clean
        return

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.end_headers()

    def do_GET(self):
        self.handle_request()

    def do_POST(self):
        self.handle_request()

    def handle_request(self):
        global suspicion_score, attn_pct, viol_counts, event_log
        path = self.path.split('?')[0]
        
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.end_headers()
        
        if path == '/status':
            data = {
                "suspicion_score": suspicion_score,
                "attn_pct": attn_pct,
                "viol_counts": viol_counts,
                "event_log": event_log
            }
            self.wfile.write(json.dumps(data).encode('utf-8'))
        elif path == '/stop':
            server_state["should_stop"] = True
            self.wfile.write(json.dumps({"status": "stopping"}).encode('utf-8'))
        else:
            self.wfile.write(json.dumps({"error": "not found"}).encode('utf-8'))

def run_api_server():
    server_address = ('localhost', 8888)
    try:
        httpd = HTTPServer(server_address, ProctoringHTTPServer)
        while not server_state["should_stop"]:
            httpd.handle_request()
        httpd.server_close()
    except Exception as e:
        print(f"API Server error: {e}")

threading.Thread(target=run_api_server, daemon=True).start()

# ─────────────────────────────────────────────
#  YOLO ASYNC
# ─────────────────────────────────────────────
YOLO_EVERY  = 6      # run YOLO every N frames
_yolo_cache = []
_yolo_lock  = threading.Lock()
_yolo_busy  = False


def _yolo_worker(img):
    global _yolo_busy, _yolo_cache
    try:
        res = yolo_model(img, verbose=False, imgsz=320)
        with _yolo_lock:
            _yolo_cache = res
    finally:
        _yolo_busy = False


# ─────────────────────────────────────────────
#  SMOOTHING BUFFERS
# ─────────────────────────────────────────────
tilt_buf    = deque(maxlen=10)
ear_buf     = deque(maxlen=14)
mar_buf     = deque(maxlen=6)

# Drowsiness / talking sustained counters
drowsy_ctr  = 0
talking_ctr = 0

# ─────────────────────────────────────────────
#  FACE MESH LANDMARK INDICES
# ─────────────────────────────────────────────
# EAR — 6-point per eye  (P1 P2 P3 | P4 P5 P6 = left/right corners + vertical pairs)
LEFT_EYE  = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# MAR — mouth open ratio
MOUTH_T = 13   # inner upper lip
MOUTH_B = 14   # inner lower lip
MOUTH_L = 78   # left corner
MOUTH_R = 308  # right corner

# Nose tip
NOSE_TIP = 1

# Gaze eye corners
L_EYE_OUTER = 33
R_EYE_OUTER = 263

# Thresholds
EAR_THRESH      = 0.22    # below → eyes closed
MAR_THRESH      = 0.45    # above → mouth open / talking
TILT_THRESH     = 0.05    # head roll threshold (normalised)
DROWSY_FRAMES   = 18      # consecutive closed-eye frames before alert
TALKING_FRAMES  = 10
GAZE_L_RATIO    = 0.32    # eye_cx / w < this → looking left
GAZE_R_RATIO    = 0.68
GAZE_D_RATIO    = 0.72    # nose_y / h > this → head bowed down

# ─────────────────────────────────────────────
#  UTILITY FUNCTIONS
# ─────────────────────────────────────────────

def euc(a, b):
    return np.linalg.norm(np.subtract(a, b))


def calc_ear(pts):
    """Eye Aspect Ratio from 6 (x,y) points."""
    A = euc(pts[1], pts[5])
    B = euc(pts[2], pts[4])
    C = euc(pts[0], pts[3])
    return (A + B) / (2.0 * C + 1e-6)


def calc_mar(t, b, l, r):
    """Mouth Aspect Ratio."""
    return euc(t, b) / (euc(l, r) + 1e-6)


def fmt_time(sec):
    m, s = divmod(int(sec), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def log_event(event: str, score: int) -> bool:
    global suspicion_score, flash_until, flash_msg, flash_color
    now = time.time()
    if now - cooldowns.get(event, 0) < COOLDOWN_SEC:
        return False
    cooldowns[event] = now
    suspicion_score += score
    ts = time.strftime("%H:%M:%S")
    event_log.append([ts, event, score, suspicion_score])
    viol_counts[event] = viol_counts.get(event, 0) + 1
    print(f"[{ts}] ⚠  {event}  (+{score} → {suspicion_score})")
    flash_until = now + 0.65
    flash_msg   = event.upper()
    flash_color = C_DANGER if score >= 20 else C_WARN
    return True


def save_shot(img, label):
    os.makedirs("violations", exist_ok=True)
    fname = f"violations/{label}_{int(time.time()*1000)}.jpg"
    cv2.imwrite(fname, img)


def risk_info(score):
    if score > 150: return "CRITICAL", C_DANGER
    if score > 100: return "HIGH",     (0, 60, 230)
    if score > 50:  return "MEDIUM",   C_WARN
    return "LOW",   C_ACCENT


def put(img, text, pos, color=C_WHITE, scale=0.55, thick=1):
    cv2.putText(img, text, pos, FONT, scale, color, thick, cv2.LINE_AA)


def draw_rounded_rect(img, x1, y1, x2, y2, color, filled=True, r=8, border_color=None, border_thick=1):
    """Draw a filled and/or outlined rounded rectangle."""
    if filled:
        cv2.rectangle(img, (x1+r, y1),   (x2-r, y2),   color, -1)
        cv2.rectangle(img, (x1,   y1+r), (x2,   y2-r), color, -1)
        for cx, cy in [(x1+r, y1+r), (x2-r, y1+r), (x1+r, y2-r), (x2-r, y2-r)]:
            cv2.circle(img, (cx, cy), r, color, -1)
    if border_color:
        cv2.rectangle(img, (x1+r, y1),   (x2-r, y1),   border_color, border_thick)
        cv2.rectangle(img, (x1+r, y2),   (x2-r, y2),   border_color, border_thick)
        cv2.rectangle(img, (x1,   y1+r), (x1,   y2-r), border_color, border_thick)
        cv2.rectangle(img, (x2,   y1+r), (x2,   y2-r), border_color, border_thick)
        for cx, cy in [(x1+r, y1+r), (x2-r, y1+r), (x1+r, y2-r), (x2-r, y2-r)]:
            cv2.ellipse(img, (cx, cy), (r, r), 0, 0, 360, border_color, border_thick)


def draw_pill_button(img, x, y, key_text, desc_text, key_color=(40,40,60), key_fg=(220,220,255)):
    """Draw a professional pill-shaped hotkey button."""
    pad_x, pad_y = 7, 4
    # Measure key badge size
    (kw, kh), _ = cv2.getTextSize(key_text, FONT, 0.40, 1)
    (dw, _),  _ = cv2.getTextSize(desc_text, FONT, 0.38, 1)
    key_box_w = kw + pad_x * 2
    key_box_h = kh + pad_y * 2 + 2
    # Key pill (dark with border)
    draw_rounded_rect(img, x, y, x + key_box_w, y + key_box_h,
                      (50, 50, 72), filled=True, r=5,
                      border_color=(90, 90, 130), border_thick=1)
    cv2.putText(img, key_text,
                (x + pad_x, y + kh + pad_y),
                FONT, 0.40, key_fg, 1, cv2.LINE_AA)
    # Description label
    cv2.putText(img, desc_text,
                (x + key_box_w + 8, y + kh + pad_y),
                FONT, 0.38, (190, 190, 210), 1, cv2.LINE_AA)
    return key_box_h + 6   # vertical step


def draw_status_chip(img, x, y_center, label, value, val_color):
    """Draw a horizontal chip: [LABEL  VALUE] with colored value."""
    pad_x, pad_y = 8, 5
    (lw, lh), _ = cv2.getTextSize(label, FONT, 0.36, 1)
    (vw, vh), _ = cv2.getTextSize(value, FONT, 0.40, 1)
    chip_w = pad_x + lw + 6 + vw + pad_x
    chip_h = max(lh, vh) + pad_y * 2
    y1 = y_center - chip_h // 2
    y2 = y_center + chip_h // 2
    # Chip background
    draw_rounded_rect(img, x, y1, x + chip_w, y2,
                      (32, 32, 46), filled=True, r=6,
                      border_color=(60, 60, 85), border_thick=1)
    # Label (dim)
    cv2.putText(img, label,
                (x + pad_x, y_center + lh // 2 - 1),
                FONT, 0.36, (110, 110, 140), 1, cv2.LINE_AA)
    # Value (colored)
    cv2.putText(img, value,
                (x + pad_x + lw + 6, y_center + vh // 2 - 1),
                FONT, 0.40, val_color, 1, cv2.LINE_AA)
    return chip_w + 8   # horizontal step


# ─────────────────────────────────────────────
#  DRAW  TOP BAR
# ─────────────────────────────────────────────

def draw_top_bar(canvas, elapsed):
    # Background fill + subtle gradient-style bottom stripe
    canvas[0:TOP_H, :] = np.array((18, 18, 28), dtype=np.uint8)
    canvas[TOP_H-3:TOP_H, :] = np.array((30, 30, 46), dtype=np.uint8)
    cv2.line(canvas, (0, TOP_H-1), (TOTAL_W, TOP_H-1), C_LINE, 1)

    # Left accent bar
    cv2.rectangle(canvas, (0, 6), (4, TOP_H-6), C_ACCENT, -1)

    # Title (bold green)
    cv2.putText(canvas, "AI EXAM PROCTORING",
                (14, 24), FONT, 0.62, C_ACCENT, 2, cv2.LINE_AA)
    cv2.putText(canvas, "SYSTEM",
                (14, 46), FONT, 0.42, (0, 160, 90), 1, cv2.LINE_AA)

    # Student chip
    s_txt = f"  {STUDENT_NAME}  "
    (sw, sh), _ = cv2.getTextSize(s_txt, FONT, 0.42, 1)
    draw_rounded_rect(canvas, 170, 10, 170+sw+4, 10+sh+10,
                      (30, 30, 48), filled=True, r=6,
                      border_color=C_LINE, border_thick=1)
    cv2.putText(canvas, STUDENT_NAME, (178, 10+sh+2),
                FONT, 0.42, C_WHITE, 1, cv2.LINE_AA)

    # Exam chip
    e_txt = f"  {EXAM_NAME}  "
    (ew, _), _ = cv2.getTextSize(e_txt, FONT, 0.42, 1)
    ex_start = 175 + sw + 14
    draw_rounded_rect(canvas, ex_start, 10, ex_start+ew+4, 10+sh+10,
                      (30, 30, 48), filled=True, r=6,
                      border_color=C_LINE, border_thick=1)
    cv2.putText(canvas, EXAM_NAME, (ex_start+8, 10+sh+2),
                FONT, 0.42, C_GRAY, 1, cv2.LINE_AA)

    # Timer (centre of webcam area) — large, white
    timer_str = fmt_time(elapsed)
    (tw, th), _ = cv2.getTextSize(timer_str, FONT, 0.75, 2)
    tx = CAM_W // 2 - tw // 2
    cv2.putText(canvas, timer_str, (tx, TOP_H - 10),
                FONT, 0.75, C_WHITE, 2, cv2.LINE_AA)

    # Attention badge (top-right of webcam area)
    attn_col = C_ACCENT if attn_pct > 60 else C_WARN if attn_pct > 35 else C_DANGER
    a_txt = f"{attn_pct:.0f}%"
    (aw, ah), _ = cv2.getTextSize(a_txt, FONT, 0.52, 1)
    ax = CAM_W - aw - 52
    cv2.putText(canvas, "ATTN", (ax, TOP_H - 28), FONT, 0.33, C_GRAY, 1, cv2.LINE_AA)
    cv2.putText(canvas, a_txt, (ax, TOP_H - 10), FONT, 0.52, attn_col, 1, cv2.LINE_AA)


# ─────────────────────────────────────────────
#  DRAW  SIDEBAR
# ─────────────────────────────────────────────

def draw_sidebar(canvas, risk_label, risk_color, fps):
    x0 = CAM_W + 1
    canvas[TOP_H:TOP_H+CAM_H, x0:] = np.array(C_PANEL, dtype=np.uint8)

    y = TOP_H   # absolute y on canvas

    # ══════════════════════════════════════
    #  RISK CARD  (glowing border effect)
    # ══════════════════════════════════════
    card_x1, card_y1 = x0 + 8, y + 8
    card_x2, card_y2 = TOTAL_W - 8, y + 82

    # Glow: draw progressively transparent outer rects
    glow_col = tuple(max(0, c - 120) for c in risk_color)
    for g in range(3, 0, -1):
        cv2.rectangle(canvas,
                      (card_x1 - g, card_y1 - g),
                      (card_x2 + g, card_y2 + g),
                      glow_col, 1)
    # Card fill
    draw_rounded_rect(canvas, card_x1, card_y1, card_x2, card_y2,
                      risk_color, filled=True, r=8,
                      border_color=C_WHITE, border_thick=1)
    # "RISK LEVEL" label (top-left of card)
    cv2.putText(canvas, "RISK LEVEL",
                (card_x1 + 10, card_y1 + 18),
                FONT, 0.38, (220, 220, 220), 1, cv2.LINE_AA)
    # Score number (top-right)
    sc_txt = f"#{suspicion_score}"
    (scw, _), _ = cv2.getTextSize(sc_txt, FONT, 0.40, 1)
    cv2.putText(canvas, sc_txt,
                (card_x2 - scw - 10, card_y1 + 18),
                FONT, 0.40, (220, 220, 220), 1, cv2.LINE_AA)
    # Divider inside card
    cv2.line(canvas, (card_x1+6, card_y1+24), (card_x2-6, card_y1+24), (255,255,255,60), 1)
    # Risk label (large, bold)
    (rlw, rlh), _ = cv2.getTextSize(risk_label, FONT, 1.0, 3)
    cv2.putText(canvas, risk_label,
                (card_x1 + (card_x2 - card_x1 - rlw) // 2, card_y2 - 14),
                FONT, 1.0, C_WHITE, 3, cv2.LINE_AA)

    # ══════════════════════════════════════
    #  ATTENTION BAR
    # ══════════════════════════════════════
    y += 92
    cv2.putText(canvas, "ATTENTION RATE",
                (x0 + 10, y + 13), FONT, 0.38, C_GRAY, 1, cv2.LINE_AA)
    pct_txt = f"{attn_pct:.0f}%"
    (pw, _), _ = cv2.getTextSize(pct_txt, FONT, 0.42, 1)
    attn_col = C_ACCENT if attn_pct > 65 else C_WARN if attn_pct > 35 else C_DANGER
    cv2.putText(canvas, pct_txt,
                (TOTAL_W - pw - 10, y + 13), FONT, 0.42, attn_col, 1, cv2.LINE_AA)

    bar_x  = x0 + 10
    bar_w  = SIDEBAR_W - 22
    bar_h  = 9
    bar_y  = y + 20
    # Track (rounded)
    draw_rounded_rect(canvas, bar_x, bar_y, bar_x + bar_w, bar_y + bar_h,
                      (42, 42, 58), filled=True, r=4)
    # Fill (rounded)
    fill_w = max(8, int(bar_w * attn_pct / 100))
    draw_rounded_rect(canvas, bar_x, bar_y, bar_x + fill_w, bar_y + bar_h,
                      attn_col, filled=True, r=4)

    # ── Divider ──
    y += 40
    cv2.line(canvas, (x0 + 8, y), (TOTAL_W - 8, y), C_LINE, 1)

    # ══════════════════════════════════════
    #  VIOLATION LOG
    # ══════════════════════════════════════
    y += 4
    cv2.putText(canvas, "VIOLATION LOG",
                (x0 + 10, y + 14), FONT, 0.38, C_GRAY, 1, cv2.LINE_AA)
    y += 20

    viol_icons = {
        "Face Missing":   ("NO FACE",  C_DANGER),
        "Multiple Faces": ("MULTI",    C_DANGER),
        "Looking Left":   ("GAZE-L",   C_WARN),
        "Looking Right":  ("GAZE-R",   C_WARN),
        "Looking Down":   ("DOWN",     C_WARN),
        "Head Tilt":      ("TILT",     C_WARN),
        "Drowsy":         ("DROWSY",   C_DANGER),
        "Talking":        ("TALKING",  C_WARN),
        "Phone Detected": ("PHONE",    C_DANGER),
        "Book / Notes":   ("BOOK",     C_WARN),
    }

    for event, count in viol_counts.items():
        row_x1 = x0 + 8
        row_x2 = TOTAL_W - 8
        row_h  = 17

        has_viol = count > 0
        # Row background (subtle highlight when violated)
        if has_viol:
            draw_rounded_rect(canvas, row_x1, y, row_x2, y + row_h,
                              (38, 28, 32), filled=True, r=4)

        # Status dot
        dot_col = viol_icons.get(event, ("!", C_GRAY))[1] if has_viol else (55, 55, 70)
        cv2.circle(canvas, (row_x1 + 8, y + row_h // 2), 4, dot_col, -1)

        # Event name
        name_col = (210, 210, 220) if has_viol else C_GRAY
        cv2.putText(canvas, event,
                    (row_x1 + 18, y + 12),
                    FONT, 0.36, name_col, 1, cv2.LINE_AA)

        # Count pill (right side)
        if has_viol:
            cnt_txt = str(count)
            cnt_col = C_DANGER if count > 2 else C_WARN
            (cw, ch), _ = cv2.getTextSize(cnt_txt, FONT, 0.36, 1)
            pill_x1 = row_x2 - cw - 10
            pill_x2 = row_x2 - 2
            draw_rounded_rect(canvas, pill_x1, y + 3, pill_x2, y + row_h - 3,
                              cnt_col, filled=True, r=4)
            cv2.putText(canvas, cnt_txt,
                        (pill_x1 + (pill_x2 - pill_x1 - cw) // 2, y + 12),
                        FONT, 0.36, C_WHITE, 1, cv2.LINE_AA)
        y += row_h + 2

    # ── Divider ──
    cv2.line(canvas, (x0 + 8, y + 3), (TOTAL_W - 8, y + 3), C_LINE, 1)

    # ══════════════════════════════════════
    #  HOTKEY BUTTONS  (pill-style)
    # ══════════════════════════════════════
    y += 10
    cv2.putText(canvas, "CONTROLS",
                (x0 + 10, y + 13), FONT, 0.38, C_GRAY, 1, cv2.LINE_AA)
    y += 18

    hotkeys = [
        ("F",     "Toggle Fullscreen",  C_ACCENT),
        ("S",     "Screenshot",         (100, 180, 255)),
        ("Q",     "Quit & Save Report", (100, 100, 180)),
    ]
    for key_lbl, desc_lbl, key_col in hotkeys:
        # Key pill
        (kw, kh), _ = cv2.getTextSize(key_lbl, FONT, 0.42, 1)
        kpx, kpy = x0 + 10, y
        kp_w, kp_h = kw + 14, kh + 10
        draw_rounded_rect(canvas, kpx, kpy, kpx + kp_w, kpy + kp_h,
                          (38, 38, 58), filled=True, r=5,
                          border_color=key_col, border_thick=1)
        cv2.putText(canvas, key_lbl,
                    (kpx + 7, kpy + kh + 4),
                    FONT, 0.42, key_col, 1, cv2.LINE_AA)
        # Description
        cv2.putText(canvas, desc_lbl,
                    (kpx + kp_w + 8, kpy + kh + 4),
                    FONT, 0.37, (185, 185, 210), 1, cv2.LINE_AA)
        y += kp_h + 6

    # ── FPS chip (bottom) ──
    fps_y = TOP_H + CAM_H - 18
    fps_txt = f"FPS  {fps:.1f}"
    (fw, fh), _ = cv2.getTextSize(fps_txt, FONT, 0.37, 1)
    draw_rounded_rect(canvas, x0 + 8, fps_y - fh - 4, x0 + fw + 22, fps_y + 4,
                      (28, 28, 40), filled=True, r=4,
                      border_color=C_LINE, border_thick=1)
    cv2.putText(canvas, fps_txt, (x0 + 14, fps_y),
                FONT, 0.37, C_GRAY, 1, cv2.LINE_AA)


# ─────────────────────────────────────────────
#  DRAW  BOTTOM STATUS BAR
# ─────────────────────────────────────────────

def draw_bottom_bar(canvas, status_list):
    y0  = TOP_H + CAM_H
    mid = y0 + BOT_H // 2
    canvas[y0:, :CAM_W + 1] = np.array((14, 14, 20), dtype=np.uint8)
    cv2.line(canvas, (0, y0), (CAM_W, y0), C_LINE, 1)

    x = 8
    for label, value, val_color in status_list:
        if x + 80 > CAM_W - 10:
            break
        step = draw_status_chip(canvas, x, mid, label, value, val_color)
        x += step


# ─────────────────────────────────────────────
#  WINDOW
# ─────────────────────────────────────────────
WIN = "AI Exam Proctoring System"
cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WIN, TOTAL_W, TOTAL_H)

print("=" * 55)
print("  AI INTELLIGENT EXAM PROCTORING SYSTEM")
print(f"  Student : {STUDENT_NAME}")
print(f"  Exam    : {EXAM_NAME}")
print("  Press F=Fullscreen  S=Screenshot  R=Reset  Q=Quit")
print("=" * 55)

# ─────────────────────────────────────────────
#  MAIN LOOP
# ─────────────────────────────────────────────
while True:
    ok, frame = cap.read()
    if not ok:
        break

    frame_counter += 1
    frame = cv2.flip(frame, 1)
    frame = cv2.resize(frame, (CAM_W, CAM_H))
    h, w  = CAM_H, CAM_W

    # Downscale for MediaPipe (keeps display at full-res)
    sml   = cv2.resize(frame, (320, 240), interpolation=cv2.INTER_NEAREST)
    rgb   = cv2.cvtColor(sml, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False
    sx, sy = w / 320.0, h / 240.0

    now = time.time()
    session_elapsed = now - SESSION_START

    total_frames += 1
    is_attentive  = True

    # ────────────────────────────────
    #  FACE DETECTION
    # ────────────────────────────────
    face_res   = face_detector.process(rgb)
    face_count = 0
    face_stat  = ("FACE", "OK", C_ACCENT)

    if face_res.detections:
        face_count = len(face_res.detections)
        last_face_seen = now

        if face_count > 1:
            face_stat = ("FACE", f"{face_count} DETECTED!", C_DANGER)
            # Draw a bold red border on the webcam area
            cv2.rectangle(frame, (3, 3), (w-3, h-3), (0, 0, 200), 4)
            put(frame, "!! MULTIPLE PERSONS !!", (20, 55), C_DANGER, 0.9, 3)
            is_attentive = False
            if log_event("Multiple Faces", 30):
                save_shot(frame, "multi_face")
    else:
        if now - last_face_seen > 2.5:
            face_stat = ("FACE", "MISSING", C_DANGER)
            put(frame, "FACE NOT VISIBLE", (20, 55), C_DANGER, 0.85, 2)
            is_attentive = False
            log_event("Face Missing", 20)

    # ────────────────────────────────
    #  FACE MESH  (landmarks)
    # ────────────────────────────────
    mesh_res = face_mesh_det.process(rgb)

    eye_stat   = ("EYES",  "OPEN",     C_ACCENT)
    mouth_stat = ("MOUTH", "CLOSED",   C_ACCENT)
    head_stat  = ("HEAD",  "STRAIGHT", C_ACCENT)
    gaze_stat  = ("GAZE",  "CENTER",   C_ACCENT)

    if mesh_res.multi_face_landmarks:
        lm = mesh_res.multi_face_landmarks[0]

        # Helper: landmark → (x, y) in SMALL-frame coords
        def pt(idx):
            p = lm.landmark[idx]
            return (p.x * 320, p.y * 240)

        # Helper: landmark → pixel in FULL-frame
        def ptf(idx):
            p = lm.landmark[idx]
            return (int(p.x * 320 * sx), int(p.y * 240 * sy))

        # ── EAR (Eye Aspect Ratio) → drowsiness ──
        left_pts  = [pt(i) for i in LEFT_EYE]
        right_pts = [pt(i) for i in RIGHT_EYE]
        cur_ear   = (calc_ear(left_pts) + calc_ear(right_pts)) / 2.0
        ear_buf.append(cur_ear)
        avg_ear = sum(ear_buf) / len(ear_buf)

        # Sustained closed-eye counter
        if avg_ear < EAR_THRESH:
            drowsy_ctr += 1
        else:
            drowsy_ctr = max(0, drowsy_ctr - 2)

        if drowsy_ctr >= DROWSY_FRAMES:
            eye_stat = ("EYES", "DROWSY!", C_DANGER)
            # Animated warning: flicker tint
            tint = frame.copy()
            cv2.rectangle(tint, (0,0), (w, h), (0, 0, 100), -1)
            cv2.addWeighted(tint, 0.2, frame, 0.8, 0, frame)
            put(frame, "DROWSY / EYES CLOSED", (20, 100), C_DANGER, 0.85, 2)
            is_attentive = False
            log_event("Drowsy", 10)
        elif avg_ear < EAR_THRESH + 0.06:
            eye_stat = ("EYES", "CLOSING..", C_WARN)

        put(frame, f"EAR:{avg_ear:.2f}", (w-108, 20), C_GRAY, 0.37, 1)

        # ── MAR (Mouth Aspect Ratio) → talking ──
        cur_mar = calc_mar(pt(MOUTH_T), pt(MOUTH_B), pt(MOUTH_L), pt(MOUTH_R))
        mar_buf.append(cur_mar)
        avg_mar = sum(mar_buf) / len(mar_buf)

        if avg_mar > MAR_THRESH:
            talking_ctr += 1
            if talking_ctr >= TALKING_FRAMES:
                mouth_stat = ("MOUTH", "TALKING!", C_WARN)
                put(frame, "TALKING DETECTED", (20, 145), C_YELLOW, 0.8, 2)
                is_attentive = False
                log_event("Talking", 8)
        else:
            talking_ctr = max(0, talking_ctr - 1)

        put(frame, f"MAR:{avg_mar:.2f}", (w-108, 36), C_GRAY, 0.37, 1)

        # ── Nose & gaze ──
        nose_f  = ptf(NOSE_TIP)
        l_eye_f = ptf(L_EYE_OUTER)
        r_eye_f = ptf(R_EYE_OUTER)
        eye_cx  = (l_eye_f[0] + r_eye_f[0]) // 2

        cv2.circle(frame, nose_f, 5, C_ACCENT, -1)

        # Horizontal gaze
        if eye_cx < w * GAZE_L_RATIO:
            gaze_stat = ("GAZE", "LEFT", C_WARN)
            put(frame, "LOOKING LEFT", (20, 190), C_YELLOW, 0.8, 2)
            is_attentive = False
            log_event("Looking Left", 5)
        elif eye_cx > w * GAZE_R_RATIO:
            gaze_stat = ("GAZE", "RIGHT", C_WARN)
            put(frame, "LOOKING RIGHT", (20, 190), C_YELLOW, 0.8, 2)
            is_attentive = False
            log_event("Looking Right", 5)

        # Head bowed down (reading from desk)
        if nose_f[1] > h * GAZE_D_RATIO:
            gaze_stat = ("GAZE", "DOWN", C_WARN)
            put(frame, "HEAD DOWN / READING?", (20, 235), C_WARN, 0.8, 2)
            is_attentive = False
            log_event("Looking Down", 6)

        # ── Head Tilt (smoothed) ──
        dy = abs(lm.landmark[263].y - lm.landmark[33].y)
        tilt_buf.append(dy)
        avg_tilt = sum(tilt_buf) / len(tilt_buf)

        if avg_tilt > TILT_THRESH:
            head_stat = ("HEAD", "TILTED", C_WARN)
            put(frame, "HEAD TILTED", (20, 275), (180, 100, 30), 0.8, 2)
            is_attentive = False
            log_event("Head Tilt", 4)

    # ────────────────────────────────
    #  YOLO  (async, frame-skipped, imgsz=320)
    # ────────────────────────────────
    if frame_counter % YOLO_EVERY == 0 and not _yolo_busy:
        _yolo_busy = True
        yolo_in = cv2.resize(frame, (320, 320), interpolation=cv2.INTER_NEAREST)
        threading.Thread(target=_yolo_worker, args=(yolo_in,), daemon=True).start()

    with _yolo_lock:
        cached = list(_yolo_cache)

    for result in cached:
        for box in result.boxes:
            cls  = int(box.cls[0])
            conf = float(box.conf[0])
            name = yolo_model.names[cls]

            if name == "cell phone" and conf > 0.40:
                is_attentive = False
                put(frame, "PHONE DETECTED!", (20, 315), C_DANGER, 0.9, 3)
                if log_event("Phone Detected", 40):
                    save_shot(frame, "phone")

            elif name == "book" and conf > 0.48:
                is_attentive = False
                put(frame, "BOOK / NOTES DETECTED", (20, 355), C_WARN, 0.8, 2)
                log_event("Book / Notes", 15)

    # ────────────────────────────────
    #  ATTENTION TRACKING
    # ────────────────────────────────
    if is_attentive:
        attention_frames += 1
    attn_pct = (attention_frames / max(total_frames, 1)) * 100.0

    # ── Attention indicator ring (top-left corner of webcam) ──
    ring_col = C_ACCENT if is_attentive else C_DANGER
    cv2.circle(frame, (18, 18), 10, ring_col, -1)
    cv2.circle(frame, (18, 18), 10, C_WHITE,  1)

    # ────────────────────────────────
    #  VIOLATION FLASH OVERLAY
    # ────────────────────────────────
    if time.time() < flash_until:
        alpha   = 0.30
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), flash_color, -1)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        # Centred big warning text
        (fw, fh), _ = cv2.getTextSize(flash_msg, FONT, 0.85, 2)
        tx = (w - fw) // 2
        ty = h // 2 + fh // 2
        # Shadow
        cv2.putText(frame, flash_msg, (tx+2, ty+2), FONT, 0.85, (0,0,0),   3, cv2.LINE_AA)
        cv2.putText(frame, flash_msg, (tx,   ty  ), FONT, 0.85, C_WHITE,    2, cv2.LINE_AA)

    # ────────────────────────────────
    #  RISK
    # ────────────────────────────────
    risk_label, risk_color = risk_info(suspicion_score)

    # ────────────────────────────────
    #  FPS
    # ────────────────────────────────
    now2      = time.time()
    fps       = 1.0 / max(now2 - prev_time, 1e-6)
    prev_time = now2

    # ────────────────────────────────
    #  COMPOSITE CANVAS
    # ────────────────────────────────
    canvas = np.full((TOTAL_H, TOTAL_W, 3), C_BG, dtype=np.uint8)

    # Webcam feed
    canvas[TOP_H:TOP_H+CAM_H, 0:CAM_W] = frame
    # Vertical divider between feed and sidebar
    cv2.line(canvas, (CAM_W, TOP_H), (CAM_W, TOP_H+CAM_H), C_LINE, 1)

    draw_top_bar(canvas, session_elapsed)
    draw_sidebar(canvas, risk_label, risk_color, fps)
    draw_bottom_bar(canvas, [face_stat, eye_stat, mouth_stat, head_stat, gaze_stat])

    cv2.imshow(WIN, canvas)

    # ────────────────────────────────
    #  KEYBOARD CONTROLS
    # ────────────────────────────────
    key = cv2.waitKey(1) & 0xFF

    if key in (27, ord('q'), ord('Q')) or server_state["should_stop"]:
        break

    elif key in (ord('f'), ord('F')):
        is_fullscreen = not is_fullscreen
        cv2.setWindowProperty(
            WIN, cv2.WND_PROP_FULLSCREEN,
            cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL
        )

    elif key in (ord('s'), ord('S')):
        save_shot(canvas, "screenshot")
        print(f"[Screenshot saved → violations/]")


# ─────────────────────────────────────────────
#  REPORT GENERATION
# ─────────────────────────────────────────────
cap.release()
cv2.destroyAllWindows()

df = pd.DataFrame(
    event_log,
    columns=["Time", "Event", "Score Delta", "Total Score"]
)
df.to_csv("Proctoring_Report.csv", index=False)

session_dur = time.time() - SESSION_START
total_viols = sum(viol_counts.values())

print(f"\n{'═'*52}")
print(f"  PROCTORING SESSION REPORT")
print(f"{'─'*52}")
print(f"  Student         : {STUDENT_NAME}")
print(f"  Exam            : {EXAM_NAME}")
print(f"  Session Duration: {fmt_time(session_dur)}")
print(f"{'─'*52}")
print(f"  Final Score     : {suspicion_score}")
print(f"  Attention Rate  : {attn_pct:.1f}%")
print(f"  Total Violations: {total_viols}")
print(f"{'─'*52}")
for event, count in viol_counts.items():
    if count > 0:
        print(f"  {event:<22}: {count}")
print(f"{'─'*52}")

if suspicion_score < 50:
    verdict = "NORMAL — No significant issues detected."
elif suspicion_score < 100:
    verdict = "WARNING — Minor suspicious behaviour observed."
elif suspicion_score < 150:
    verdict = "SUSPICIOUS — Significant violations logged."
else:
    verdict = "HIGHLY SUSPICIOUS — Multiple serious violations!"

print(f"  Verdict: {verdict}")
print(f"  Report saved → Proctoring_Report.csv")
print(f"{'═'*52}\n")