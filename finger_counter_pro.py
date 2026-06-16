import cv2
import mediapipe as mp
import time
import math
import numpy as np
from collections import deque

# ── MediaPipe setup ───────────────────────────────────────────────────────────
mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles  = mp.solutions.drawing_styles

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=4,                   # support up to 4 hands (2 people)
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6,
)

# ── Landmark indices ──────────────────────────────────────────────────────────
FINGER_TIPS = [
    mp_hands.HandLandmark.INDEX_FINGER_TIP,
    mp_hands.HandLandmark.MIDDLE_FINGER_TIP,
    mp_hands.HandLandmark.RING_FINGER_TIP,
    mp_hands.HandLandmark.PINKY_TIP,
]
FINGER_PIPS = [
    mp_hands.HandLandmark.INDEX_FINGER_PIP,
    mp_hands.HandLandmark.MIDDLE_FINGER_PIP,
    mp_hands.HandLandmark.RING_FINGER_PIP,
    mp_hands.HandLandmark.PINKY_PIP,
]
FINGER_MCPS = [
    mp_hands.HandLandmark.INDEX_FINGER_MCP,
    mp_hands.HandLandmark.MIDDLE_FINGER_MCP,
    mp_hands.HandLandmark.RING_FINGER_MCP,
    mp_hands.HandLandmark.PINKY_MCP,
]
THUMB_TIP  = mp_hands.HandLandmark.THUMB_TIP
THUMB_IP   = mp_hands.HandLandmark.THUMB_IP
THUMB_MCP  = mp_hands.HandLandmark.THUMB_MCP
WRIST      = mp_hands.HandLandmark.WRIST
INDEX_MCP  = mp_hands.HandLandmark.INDEX_FINGER_MCP
PINKY_MCP  = mp_hands.HandLandmark.PINKY_MCP
MIDDLE_TIP = mp_hands.HandLandmark.MIDDLE_FINGER_TIP
MIDDLE_MCP = mp_hands.HandLandmark.MIDDLE_FINGER_MCP

FINGER_NAMES = ["Thumb", "Index", "Middle", "Ring", "Pinky"]

# ── Colors per hand slot ──────────────────────────────────────────────────────
HAND_COLORS = [
    (100, 220, 255),   # cyan
    (255, 160, 80),    # orange
    (120, 255, 120),   # green
    (255, 100, 180),   # pink
]


# ── Hand orientation detection ────────────────────────────────────────────────
def detect_orientation(lm):
    """
    Returns:
      facing   : 'palm' or 'back'
      rotation : 'vertical', 'horizontal-left', 'horizontal-right', 'inverted'
    """
    wrist     = np.array([lm[WRIST].x,      lm[WRIST].y])
    mid_mcp   = np.array([lm[MIDDLE_MCP].x, lm[MIDDLE_MCP].y])
    index_mcp = np.array([lm[INDEX_MCP].x,  lm[INDEX_MCP].y])
    pinky_mcp = np.array([lm[PINKY_MCP].x,  lm[PINKY_MCP].y])

    # ── Palm vs back via z depth of knuckles ─────────────────────────────────
    # When palm faces camera: index MCP z < pinky MCP z  (index closer)
    # When back faces camera: pinky MCP z < index MCP z
    facing = "palm" if lm[INDEX_MCP].z < lm[PINKY_MCP].z else "back"

    # ── Rotation via wrist→mid_mcp vector angle ───────────────────────────────
    vec   = mid_mcp - wrist
    angle = math.degrees(math.atan2(-vec[1], vec[0]))   # -y because y flips down

    if   -45  <= angle <  45:   rotation = "horizontal-right"
    elif  45  <= angle < 135:   rotation = "vertical"
    elif angle >= 135 or angle < -135: rotation = "inverted"
    else:                       rotation = "horizontal-left"

    return facing, rotation


# ── Finger counting: normal (vertical) ───────────────────────────────────────
def count_vertical(lm, handedness_label, facing):
    """Standard tip-above-PIP counting for vertical hand."""
    flags = []

    # Thumb: use x axis, aware of hand side AND facing
    tip_x = lm[THUMB_TIP].x
    ip_x  = lm[THUMB_IP].x
    if handedness_label == "Right":
        flags.append(tip_x < ip_x if facing == "palm" else tip_x > ip_x)
    else:
        flags.append(tip_x > ip_x if facing == "palm" else tip_x < ip_x)

    for tip_id, pip_id in zip(FINGER_TIPS, FINGER_PIPS):
        flags.append(lm[tip_id].y < lm[pip_id].y)

    return flags


# ── Finger counting: inverted ─────────────────────────────────────────────────
def count_inverted(lm, handedness_label, facing):
    """Hand is upside-down — tip must be BELOW pip."""
    flags = []

    tip_x = lm[THUMB_TIP].x
    ip_x  = lm[THUMB_IP].x
    if handedness_label == "Right":
        flags.append(tip_x > ip_x if facing == "palm" else tip_x < ip_x)
    else:
        flags.append(tip_x < ip_x if facing == "palm" else tip_x > ip_x)

    for tip_id, pip_id in zip(FINGER_TIPS, FINGER_PIPS):
        flags.append(lm[tip_id].y > lm[pip_id].y)

    return flags


# ── Finger counting: horizontal ───────────────────────────────────────────────
def count_horizontal(lm, rotation):
    """
    Hand is sideways. Use x-axis spread instead of y.
    horizontal-right: fingers point right → tip.x > mcp.x means extended
    horizontal-left:  fingers point left  → tip.x < mcp.x means extended
    """
    flags = []
    pointing_right = (rotation == "horizontal-right")

    # Thumb (use y axis when hand is horizontal)
    tip_y  = lm[THUMB_TIP].y
    ip_y   = lm[THUMB_IP].y
    flags.append(tip_y < ip_y)   # thumb up = raised (works in horizontal pose)

    for tip_id, mcp_id in zip(FINGER_TIPS, FINGER_MCPS):
        if pointing_right:
            flags.append(lm[tip_id].x > lm[mcp_id].x)
        else:
            flags.append(lm[tip_id].x < lm[mcp_id].x)

    return flags


# ── Master counter dispatcher ─────────────────────────────────────────────────
def analyze_hand(hand_lm, handedness_label):
    lm      = hand_lm.landmark
    facing, rotation = detect_orientation(lm)

    if rotation == "vertical":
        flags = count_vertical(lm, handedness_label, facing)
    elif rotation == "inverted":
        flags = count_inverted(lm, handedness_label, facing)
    else:
        flags = count_horizontal(lm, rotation)

    count = sum(flags)
    return count, flags, facing, rotation


# ── Geometry helpers ──────────────────────────────────────────────────────────
def lm_to_px(lm_point, w, h):
    return int(lm_point.x * w), int(lm_point.y * h)


def draw_rounded_rect(img, x, y, w, h, r, color, alpha=0.6):
    overlay = img.copy()
    cv2.rectangle(overlay, (x + r, y), (x + w - r, y + h), color, -1)
    cv2.rectangle(overlay, (x, y + r), (x + w, y + h - r), color, -1)
    for cx, cy in [(x+r, y+r), (x+w-r, y+r), (x+r, y+h-r), (x+w-r, y+h-r)]:
        cv2.circle(overlay, (cx, cy), r, color, -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)


def draw_finger_arc(frame, hand_lm, flags, color, w, h):
    """Draw glowing arc segments on raised fingers."""
    tip_ids = [THUMB_TIP] + list(FINGER_TIPS)
    pip_ids = [THUMB_IP]  + list(FINGER_PIPS)
    mcp_ids = [THUMB_MCP] + list(FINGER_MCPS)

    for i, (tip_id, pip_id, mcp_id) in enumerate(zip(tip_ids, pip_ids, mcp_ids)):
        lm = hand_lm.landmark
        tip = lm_to_px(lm[tip_id], w, h)
        pip = lm_to_px(lm[pip_id], w, h)
        mcp = lm_to_px(lm[mcp_id], w, h)

        dot_color = color if flags[i] else (60, 60, 60)
        thickness = 3 if flags[i] else 1

        cv2.line(frame, mcp, pip, dot_color, thickness, cv2.LINE_AA)
        cv2.line(frame, pip, tip, dot_color, thickness, cv2.LINE_AA)
        cv2.circle(frame, tip, 7 if flags[i] else 4, dot_color, -1)
        if flags[i]:
            cv2.circle(frame, tip, 11, dot_color, 1, cv2.LINE_AA)


# ── HUD drawing ───────────────────────────────────────────────────────────────
def draw_main_hud(frame, total, hand_data, fps, history):
    h, w = frame.shape[:2]

    # ── Left dark panel ───────────────────────────────────────────────────────
    draw_rounded_rect(frame, 0, 0, 230, h, 0, (10, 10, 10), alpha=0.65)

    # ── Total count ───────────────────────────────────────────────────────────
    count_colors = {
        0:  (80,  80,  80),
        1:  (255, 230, 80),
        2:  (80,  220, 130),
        3:  (80,  190, 255),
        4:  (200, 90,  255),
        5:  (255, 90,  90),
        6:  (255, 160, 60),
        7:  (60,  255, 200),
        8:  (255, 80,  160),
        9:  (120, 200, 255),
        10: (200, 255, 80),
    }
    clr = count_colors.get(min(total, 10), (255, 255, 255))

    # Shadow
    cv2.putText(frame, str(total), (38, 168),
                cv2.FONT_HERSHEY_SIMPLEX, 7.5, (0, 0, 0), 22, cv2.LINE_AA)
    # Main digit
    cv2.putText(frame, str(total), (38, 168),
                cv2.FONT_HERSHEY_SIMPLEX, 7.5, clr, 10, cv2.LINE_AA)
    # Thin white outline
    cv2.putText(frame, str(total), (38, 168),
                cv2.FONT_HERSHEY_SIMPLEX, 7.5, (255, 255, 255), 2, cv2.LINE_AA)

    cv2.putText(frame, "total fingers", (28, 212),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1, cv2.LINE_AA)

    # ── Divider ───────────────────────────────────────────────────────────────
    cv2.line(frame, (18, 228), (212, 228), (50, 50, 50), 1)

    # ── Per-hand info ─────────────────────────────────────────────────────────
    y = 252
    for i, (label, cnt, facing, rotation) in enumerate(hand_data):
        hc = HAND_COLORS[i % len(HAND_COLORS)]

        # Hand label + count
        cv2.putText(frame, f"Hand {i+1}  ({label})", (18, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, hc, 1, cv2.LINE_AA)
        y += 22

        # Finger mini-bars
        bar_x = 18
        for fi in range(5):
            raised = (cnt > fi)   # rough visual only
            bc = hc if raised else (45, 45, 45)
            cv2.rectangle(frame, (bar_x, y - 12), (bar_x + 26, y), bc, -1)
            bar_x += 30
        y += 6

        # Orientation badges
        face_color = (80, 200, 120) if facing == "palm" else (200, 120, 80)
        rot_color  = (160, 160, 255)
        cv2.putText(frame, facing,    (18, y + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, face_color, 1, cv2.LINE_AA)
        cv2.putText(frame, rotation,  (80, y + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, rot_color,  1, cv2.LINE_AA)
        y += 32

        cv2.line(frame, (18, y), (212, y), (40, 40, 40), 1)
        y += 14

    # ── History sparkline ─────────────────────────────────────────────────────
    if len(history) > 2:
        sx, sy, sw, sh = 18, h - 90, 194, 50
        cv2.rectangle(frame, (sx, sy), (sx + sw, sy + sh), (25, 25, 25), -1)
        cv2.putText(frame, "history", (sx, sy - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 80, 80), 1, cv2.LINE_AA)
        pts = list(history)
        max_v = max(max(pts), 1)
        step  = sw / (len(pts) - 1)
        coords = [(int(sx + j * step),
                   int(sy + sh - (v / max_v) * (sh - 4)))
                  for j, v in enumerate(pts)]
        for a, b in zip(coords, coords[1:]):
            cv2.line(frame, a, b, (80, 180, 255), 2, cv2.LINE_AA)

    # ── FPS ───────────────────────────────────────────────────────────────────
    cv2.putText(frame, f"FPS {fps:.0f}", (18, h - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (70, 70, 70), 1, cv2.LINE_AA)

    # ── Top banner ────────────────────────────────────────────────────────────
    draw_rounded_rect(frame, w // 2 - 220, 10, 440, 46, 8, (10, 10, 10), alpha=0.6)
    title = "Advanced Finger Counter  |  Up to 4 hands"
    cv2.putText(frame, title, (w // 2 - 205, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1, cv2.LINE_AA)

    # ── Controls hint (bottom right) ─────────────────────────────────────────
    cv2.putText(frame, "Q quit   S screenshot", (w - 240, h - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (70, 70, 70), 1, cv2.LINE_AA)


def draw_hand_label_chip(frame, hand_lm, label, index, count, w, h):
    """Floating chip above each wrist."""
    lm   = hand_lm.landmark
    wx   = int(lm[WRIST].x * w)
    wy   = int(lm[WRIST].y * h)
    hc   = HAND_COLORS[index % len(HAND_COLORS)]
    text = f"Hand {index+1}: {count}"
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    px, py = wx - tw // 2, wy + 30

    draw_rounded_rect(frame, px - 8, py - 20, tw + 16, 28, 6, (15, 15, 15), alpha=0.7)
    cv2.putText(frame, text, (px, py),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, hc, 1, cv2.LINE_AA)


# ── FPS counter ───────────────────────────────────────────────────────────────
class FPS:
    def __init__(self, alpha=0.08):
        self.fps  = 0.0
        self.prev = time.time()
        self.a    = alpha

    def tick(self):
        now      = time.time()
        inst     = 1.0 / max(now - self.prev, 1e-6)
        self.fps = self.a * inst + (1 - self.a) * self.fps
        self.prev = now
        return self.fps


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        return

    fps_counter  = FPS()
    count_history = deque(maxlen=60)
    shot_idx     = 0

    print("[INFO] Advanced Finger Counter running.")
    print("       Show up to 4 hands (2 people), any orientation.")
    print("       Q = quit  |  S = screenshot")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame  = cv2.flip(frame, 1)
        h, w   = frame.shape[:2]
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = hands.process(rgb)
        rgb.flags.writeable = True

        total     = 0
        hand_data = []     # (label, count, facing, rotation)

        if results.multi_hand_landmarks:
            for idx, (hand_lm, hand_info) in enumerate(zip(
                    results.multi_hand_landmarks,
                    results.multi_handedness)):

                label = hand_info.classification[0].label
                hc    = HAND_COLORS[idx % len(HAND_COLORS)]

                # Custom skeleton with hand color
                mp_drawing.draw_landmarks(
                    frame, hand_lm,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=hc,          thickness=2, circle_radius=2),
                    mp_drawing.DrawingSpec(color=(60, 60, 60), thickness=1),
                )

                cnt, flags, facing, rotation = analyze_hand(hand_lm, label)
                total += cnt
                hand_data.append((label, cnt, facing, rotation))

                draw_finger_arc(frame, hand_lm, flags, hc, w, h)
                draw_hand_label_chip(frame, hand_lm, label, idx, cnt, w, h)

        count_history.append(total)
        fps = fps_counter.tick()
        draw_main_hud(frame, total, hand_data, fps, count_history)

        cv2.imshow("Advanced Finger Counter", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            fname = f"screenshot_{shot_idx:03d}.png"
            cv2.imwrite(fname, frame)
            print(f"[INFO] Saved {fname}")
            shot_idx += 1

    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    print("[INFO] Session ended.")


if __name__ == "__main__":
    main()