"""Real-time sign detection on the webcam, with recording for the LinkedIn video.

Keys:
  r   start / stop recording (saves a square MP4 to output/)
  c   clear the word strip at the bottom
  h   hide / show the on-screen help
  q   quit

  python scripts/live.py                    # uses models/best.pt
  python scripts/live.py --model yolo11n.pt # smoke test with the stock model (detects people, not signs)
"""
import argparse
import time
from collections import Counter, deque

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from common import ROOT, load_config, open_camera

cfg = load_config()
live = cfg["live"]

parser = argparse.ArgumentParser()
parser.add_argument("--model", default=str(ROOT / live["model"]))
parser.add_argument("--conf", type=float, default=live["conf"])
parser.add_argument("--title", default="Real-time sign language detection | YOLO11")
args = parser.parse_args()

device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
model = YOLO(args.model)
names = model.names
print(f"Model {args.model} on {device}, classes: {list(names.values())}")

# One color per class (BGR), bright enough to read on video.
PALETTE = [(255, 159, 28), (80, 200, 120), (60, 180, 255), (90, 90, 240), (200, 110, 230), (240, 200, 60),
           (180, 220, 80), (120, 120, 255)]


def pretty(name: str) -> str:
    return name.replace("_", " ").upper()


def rounded_rect(img, p1, p2, color, thickness=3, r=18):
    (x1, y1), (x2, y2) = p1, p2
    r = max(2, min(r, (x2 - x1) // 2, (y2 - y1) // 2))
    for a, b in [((x1 + r, y1), (x2 - r, y1)), ((x1 + r, y2), (x2 - r, y2)),
                 ((x1, y1 + r), (x1, y2 - r)), ((x2, y1 + r), (x2, y2 - r))]:
        cv2.line(img, a, b, color, thickness, cv2.LINE_AA)
    for c, ang in [((x1 + r, y1 + r), 180), ((x2 - r, y1 + r), 270), ((x2 - r, y2 - r), 0), ((x1 + r, y2 - r), 90)]:
        cv2.ellipse(img, c, (r, r), ang, 0, 90, color, thickness, cv2.LINE_AA)


def label_chip(img, text, x, y, color, scale=0.8):
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, 2)
    y = max(th + 12, y)
    cv2.rectangle(img, (x, y - th - 12), (x + tw + 16, y + base - 4), color, -1)
    cv2.putText(img, text, (x + 8, y - 6), cv2.FONT_HERSHEY_DUPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)


def shade(img, x1, y1, x2, y2, alpha=0.55):
    roi = img[y1:y2, x1:x2]
    img[y1:y2, x1:x2] = (roi * (1 - alpha)).astype(np.uint8)


def center_text(img, text, y, scale, color=(255, 255, 255), thick=2):
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, thick)
    cv2.putText(img, text, ((img.shape[1] - tw) // 2, y), cv2.FONT_HERSHEY_DUPLEX, scale, color, thick, cv2.LINE_AA)


def square(img):
    h, w = img.shape[:2]
    s = min(h, w)
    return img[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]


cap = open_camera(cfg)
votes = deque(maxlen=live["smooth_frames"])
caption, words = None, deque(maxlen=5)
writer, rec_path, rec_start, written = None, None, 0.0, 0
show_help = True
fps, t_prev = 0.0, time.time()

while True:
    ok, frame = cap.read()
    if not ok:
        break

    # Detect on the unmirrored frame (same as the training frames), draw on the mirrored one.
    res = model.predict(frame, imgsz=live["imgsz"], conf=args.conf, device=device, verbose=False)[0]
    view = cv2.flip(frame, 1)
    w = view.shape[1]

    top = None
    for box, cls, conf in zip(res.boxes.xyxy.tolist(), res.boxes.cls.tolist(), res.boxes.conf.tolist()):
        x1, y1, x2, y2 = map(int, box)
        x1, x2 = w - x2, w - x1  # mirror the box
        color = PALETTE[int(cls) % len(PALETTE)]
        rounded_rect(view, (x1, y1), (x2, y2), color)
        label_chip(view, f"{pretty(names[int(cls)])} {conf:.0%}", x1, y1 - 6, color)
        if top is None or conf > top[1]:
            top = (int(cls), conf)

    # Smoothed caption: a word shows only after it wins most of the recent frames.
    votes.append(top[0] if top else None)
    winner, n = Counter(votes).most_common(1)[0]
    if n >= live["smooth_min"] and winner != caption:
        caption = winner
        if caption is not None and (not words or words[-1] != names[caption]):
            words.append(names[caption])

    # Overlay: title on top, big caption + recent words at the bottom.
    out = square(view)
    s = out.shape[0]
    shade(out, 0, 0, s, 60)
    center_text(out, args.title, 40, 0.8)
    shade(out, 0, s - 150, s, s)
    if caption is not None:
        center_text(out, pretty(names[caption]), s - 75, 2.0, PALETTE[caption % len(PALETTE)], 4)
    center_text(out, "  |  ".join(pretty(x) for x in words), s - 25, 0.75, (220, 220, 220))

    now = time.time()
    fps = 0.9 * fps + 0.1 * (1.0 / max(now - t_prev, 1e-6))
    t_prev = now

    # Record the clean overlay (without help text / FPS), at a steady output fps.
    if writer is not None:
        target = int((now - rec_start) * live["output_fps"])
        frame_out = cv2.resize(out, (live["output_size"], live["output_size"]))
        while written < target:
            writer.write(frame_out)
            written += 1

    screen = out.copy()
    if show_help:
        cv2.putText(screen, f"{fps:4.1f} FPS  {device}", (12, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(screen, "r record  c clear  h help  q quit", (12, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2)
    if writer is not None:
        cv2.circle(screen, (s - 30, 90), 12, (0, 0, 255), -1)
        cv2.putText(screen, f"REC {now - rec_start:4.1f}s", (s - 150, 97), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 255), 2)
    cv2.imshow("sign detection", screen)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("c"):
        words.clear()
    elif key == ord("h"):
        show_help = not show_help
    elif key == ord("r"):
        if writer is None:
            (ROOT / "output").mkdir(exist_ok=True)
            rec_path = ROOT / "output" / f"sign_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
            size = live["output_size"]
            writer = cv2.VideoWriter(str(rec_path), cv2.VideoWriter_fourcc(*"mp4v"), live["output_fps"], (size, size))
            rec_start, written = time.time(), 0
            print("Recording ->", rec_path)
        else:
            writer.release()
            writer = None
            print("Saved", rec_path)

if writer is not None:
    writer.release()
    print("Saved", rec_path)
cap.release()
cv2.destroyAllWindows()
