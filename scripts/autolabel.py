"""Turn data/raw/<sign>/*.jpg into YOLO training data without drawing boxes.

MediaPipe finds the hand(s) in each frame. One box is drawn around all hands
found (so two-hand signs get one box), with some padding, and given the class
of the folder. Background frames get an empty label file.

Output:   data/own/images/*.jpg  +  data/own/labels/*.txt
Preview:  data/own/preview_<sign>.jpg  (check these, then delete bad raw frames
          and run again)
"""
import argparse
import shutil
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from common import ROOT, load_config

parser = argparse.ArgumentParser()
parser.add_argument("--pad", type=float, default=0.25, help="padding around the hands, as a share of box size")
parser.add_argument("--min-conf", type=float, default=0.5, help="MediaPipe hand detection confidence")
args = parser.parse_args()

cfg = load_config()
raw_dir = ROOT / "data" / "raw"
out_dir = ROOT / "data" / "own"
if out_dir.exists():
    shutil.rmtree(out_dir)
(out_dir / "images").mkdir(parents=True)
(out_dir / "labels").mkdir(parents=True)

# MediaPipe Tasks HandLandmarker (works on mediapipe 0.10.x and 1.x; the old
# mp.solutions API is gone in new versions). The model file is downloaded once.
HAND_MODEL = ROOT / "models" / "hand_landmarker.task"
HAND_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                  "hand_landmarker/float16/latest/hand_landmarker.task")
if not HAND_MODEL.exists():
    print("Downloading MediaPipe hand model ...")
    HAND_MODEL.parent.mkdir(exist_ok=True)
    urllib.request.urlretrieve(HAND_MODEL_URL, HAND_MODEL)

hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(HAND_MODEL)),
    running_mode=vision.RunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=args.min_conf,
))


def hand_box(img):
    """Returns (x1, y1, x2, y2) in pixels around all hands, or None."""
    h, w = img.shape[:2]
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    res = hands.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not res.hand_landmarks:
        return None
    pts = np.array([(lm.x * w, lm.y * h) for hand in res.hand_landmarks for lm in hand])
    x1, y1 = pts.min(axis=0)
    x2, y2 = pts.max(axis=0)
    bw, bh = x2 - x1, y2 - y1
    x1, x2 = x1 - bw * args.pad, x2 + bw * args.pad
    y1, y2 = y1 - bh * args.pad, y2 + bh * args.pad
    return max(0, x1), max(0, y1), min(w - 1, x2), min(h - 1, y2)


def contact_sheet(thumbs, path, cols=8, size=200):
    if not thumbs:
        return
    rows = (len(thumbs) + cols - 1) // cols
    sheet = np.zeros((rows * size, cols * size, 3), np.uint8)
    for i, t in enumerate(thumbs):
        r, c = divmod(i, cols)
        sheet[r * size:(r + 1) * size, c * size:(c + 1) * size] = cv2.resize(t, (size, size))
    cv2.imwrite(str(path), sheet)


folders = [(i, n) for i, n in enumerate(cfg["classes"])] + [(None, cfg["background_class"])]
for cls_id, name in folders:
    files = sorted((raw_dir / name).glob("*.jpg"))
    kept, missed, thumbs = 0, 0, []
    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            continue
        h, w = img.shape[:2]
        label = ""
        if cls_id is not None:
            box = hand_box(img)
            if box is None:
                missed += 1
                continue
            x1, y1, x2, y2 = box
            label = f"{cls_id} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n"
            if len(thumbs) < 64 and kept % max(1, len(files) // 64) == 0:
                t = img.copy()
                cv2.rectangle(t, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 4)
                thumbs.append(cv2.flip(t, 1))
        shutil.copy(f, out_dir / "images" / f.name)
        (out_dir / "labels" / f"{f.stem}.txt").write_text(label)
        kept += 1
    contact_sheet(thumbs, out_dir / f"preview_{name}.jpg")
    note = f"  ({missed} skipped, no hand found)" if missed else ""
    print(f"{name:12s} {kept:4d} labelled{note}")

print(f"\nDone. Look at {out_dir / 'preview_*.jpg'} to check the boxes.")
