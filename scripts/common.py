"""Small helpers shared by the scripts."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config() -> dict:
    with open(ROOT / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # Unquoted yes/no in YAML become True/False; turn them back into names.
    cfg["classes"] = [("yes" if c else "no") if isinstance(c, bool) else str(c) for c in cfg["classes"]]
    return cfg


def open_camera(cfg: dict):
    import cv2

    cam = cfg["camera"]
    cap = cv2.VideoCapture(cam["index"])
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam["height"])
    if not cap.isOpened():
        raise SystemExit(
            "Could not open the camera. On macOS: System Settings > Privacy & Security > "
            "Camera, and allow your terminal app (Terminal, iTerm, VS Code). Then restart it."
        )
    return cap
