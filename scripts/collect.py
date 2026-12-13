"""Record your own training frames from the webcam.

Keys:
  1..6   choose the sign (order from config.yaml)
  0      choose "background" (no sign, hands down or doing something else)
  SPACE  start / stop saving frames for the chosen sign
  q      quit

Frames are saved unmirrored to data/raw/<sign>/. The preview is mirrored so it
feels like a selfie. Move around while saving: closer/further, left/right,
tilt your hand a little. Aim for 150-250 frames per sign, ~100 for background.
"""
import time

import cv2

from common import ROOT, load_config, open_camera

SAVE_EVERY = 4  # save one frame out of every N, so frames differ from each other

cfg = load_config()
names = cfg["classes"] + [cfg["background_class"]]
raw_dir = ROOT / "data" / "raw"
for n in names:
    (raw_dir / n).mkdir(parents=True, exist_ok=True)


def count(name: str) -> int:
    return len(list((raw_dir / name).glob("*.jpg")))


cap = open_camera(cfg)
current = names[0]
saving = False
frame_i = 0

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame_i += 1

    if saving and frame_i % SAVE_EVERY == 0:
        path = raw_dir / current / f"{current}_{int(time.time() * 1000)}.jpg"
        cv2.imwrite(str(path), frame)

    view = cv2.flip(frame, 1)
    status = "SAVING" if saving else "paused"
    color = (0, 0, 255) if saving else (200, 200, 200)
    cv2.putText(view, f"{current}  [{status}]  {count(current)} frames", (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3)
    help_line = "  ".join(f"{i + 1}:{n}" for i, n in enumerate(cfg["classes"])) + "  0:background"
    cv2.putText(view, help_line, (20, view.shape[0] - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(view, "SPACE start/stop   q quit", (20, view.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    if saving:
        cv2.circle(view, (view.shape[1] - 40, 40), 15, (0, 0, 255), -1)
    cv2.imshow("collect", view)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord(" "):
        saving = not saving
    elif ord("1") <= key <= ord(str(min(9, len(cfg["classes"])))):
        current, saving = cfg["classes"][key - ord("1")], False
    elif key == ord("0"):
        current, saving = cfg["background_class"], False

cap.release()
cv2.destroyAllWindows()
print("\nFrames per sign:")
for n in names:
    print(f"  {n:12s} {count(n)}")
