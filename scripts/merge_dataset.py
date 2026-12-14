"""Merge a Roboflow YOLO export with your own labelled frames.

  python scripts/merge_dataset.py --roboflow data/roboflow --zip

- Roboflow class names are matched to ours (e.g. "Thanks", "ThankYou" -> thank_you).
  Labels of other classes are dropped; images left with no labels are skipped.
- Your own frames (data/own) are split 80/10/10. Your own val frames go to
  val_own/ as well, so you can check accuracy on *you* alone (data_own.yaml).
- Output: data/merged/ with data.yaml, and data/merged.zip with --zip (upload that to Colab).
"""
import argparse
import random
import re
import shutil
from pathlib import Path

import yaml

from common import ROOT, load_config

ALIASES = {
    "hello": ["hello", "hi"],
    "thank_you": ["thankyou", "thanks", "thank"],
    "yes": ["yes"],
    "no": ["no"],
    "i_love_you": ["iloveyou", "ily", "loveyou"],
    "please": ["please"],
}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

parser = argparse.ArgumentParser()
parser.add_argument("--roboflow", help="folder of an unzipped Roboflow YOLOv8/YOLO11 export")
parser.add_argument("--own", default=str(ROOT / "data" / "own"))
parser.add_argument("--out", default=str(ROOT / "data" / "merged"))
parser.add_argument("--zip", action="store_true", help="also write <out>.zip for Colab")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

cfg = load_config()
classes = cfg["classes"]
out = Path(args.out)
if out.exists():
    shutil.rmtree(out)
SPLITS = ["train", "val", "test", "val_own"]
for s in SPLITS:
    (out / s / "images").mkdir(parents=True)
    (out / s / "labels").mkdir(parents=True)
counts = {s: {c: 0 for c in classes} | {"_images": 0} for s in SPLITS}


def norm(s) -> str:
    if isinstance(s, bool):  # unquoted Yes/No in YAML become True/False
        s = "yes" if s else "no"
    return re.sub(r"[^a-z]", "", s.lower())


def our_id(name: str):
    n = norm(name)
    for cid, c in enumerate(classes):
        if n in ALIASES.get(c, [norm(c)]) or n == norm(c):
            return cid
    return None


def add(img: Path, label_lines: list[str], split: str, prefix: str):
    dst = f"{prefix}_{img.stem}"
    shutil.copy(img, out / split / "images" / f"{dst}{img.suffix.lower()}")
    (out / split / "labels" / f"{dst}.txt").write_text("".join(label_lines))
    counts[split]["_images"] += 1
    for line in label_lines:
        counts[split][classes[int(line.split()[0])]] += 1


# --- Roboflow export -------------------------------------------------------
if args.roboflow:
    rf = Path(args.roboflow)
    meta = yaml.safe_load((rf / "data.yaml").read_text())
    names = meta["names"]
    names = [names[k] for k in sorted(names)] if isinstance(names, dict) else names
    mapping = {i: our_id(n) for i, n in enumerate(names)}
    used = {names[i]: classes[j] for i, j in mapping.items() if j is not None}
    print("Roboflow classes used:", used)
    missing = set(classes) - set(used.values())
    if missing:
        print("Not in the Roboflow set (will come only from your own frames):", sorted(missing))

    for rf_split, split in [("train", "train"), ("valid", "val"), ("val", "val"), ("test", "test")]:
        img_dir = rf / rf_split / "images"
        if not img_dir.exists():
            continue
        for img in img_dir.iterdir():
            if img.suffix.lower() not in IMG_EXT:
                continue
            lbl = rf / rf_split / "labels" / f"{img.stem}.txt"
            lines = []
            if lbl.exists():
                for line in lbl.read_text().splitlines():
                    parts = line.split()
                    if len(parts) != 5:  # skip polygon labels
                        continue
                    new = mapping.get(int(parts[0]))
                    if new is not None:
                        lines.append(" ".join([str(new)] + parts[1:]) + "\n")
            if lines:
                add(img, lines, split, "rf")

# --- Own frames -------------------------------------------------------------
own = Path(args.own)
own_imgs = sorted(p for p in (own / "images").glob("*") if p.suffix.lower() in IMG_EXT) if own.exists() else []
random.Random(args.seed).shuffle(own_imgs)
n = len(own_imgs)
for i, img in enumerate(own_imgs):
    lines = (own / "labels" / f"{img.stem}.txt").read_text().splitlines(keepends=True)
    if i < 0.8 * n:
        add(img, lines, "train", "own")
    elif i < 0.9 * n:
        add(img, lines, "val_own", "own")
    else:
        add(img, lines, "test", "own")

# --- data.yaml --------------------------------------------------------------
if counts["train"]["_images"] == 0 or counts["val_own"]["_images"] == 0:
    raise SystemExit("No training or validation images. Record frames (collect.py) and run autolabel.py first.")
base = {"path": str(out.resolve()), "names": {i: c for i, c in enumerate(classes)}}
# Only list val folders that have images (val/ is empty when there's no Roboflow data).
val = [f"{s}/images" for s in ["val", "val_own"] if counts[s]["_images"]]
(out / "data.yaml").write_text(yaml.safe_dump(
    base | {"train": "train/images", "val": val if len(val) > 1 else val[0], "test": "test/images"},
    sort_keys=False))
(out / "data_own.yaml").write_text(yaml.safe_dump(
    base | {"train": "train/images", "val": "val_own/images"}, sort_keys=False))

print(f"\n{'split':8s} {'images':>7s} " + " ".join(f"{c:>10s}" for c in classes))
for s in SPLITS:
    print(f"{s:8s} {counts[s]['_images']:7d} " + " ".join(f"{counts[s][c]:10d}" for c in classes))

if args.zip:
    archive = shutil.make_archive(str(out), "zip", root_dir=out.parent, base_dir=out.name)
    print("\nZip for Colab:", archive)
