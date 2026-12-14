# Hand Sign Real-Time Detection With YOLO

Detects 6 signs live: **hello, thank you, yes, no, I love you, please**. It draws boxes, shows a smoothed caption, and records a square MP4 for LinkedIn.

## 0. Setup (Mac, once)
```bash
cd Hand-Sign-Real-Time-Detection-With-YOLO
python3 -m venv .venv && source .venv/bin/activate   # Python 3.11–3.13
pip install -r requirements.txt
python scripts/check_camera.py        # macOS asks for camera access the first time
```
If the camera doesn't open: System Settings → Privacy & Security → Camera → turn on your terminal app, then restart it.

## 1. Public dataset (optional)
The model trains fine on your own frames alone: it only has to recognise you, at your camera distance. To add public data, download a Roboflow Universe dataset whose classes include these **words**. An alphabet (A–Z) dataset won't match. Use the **YOLOv11** format, and pick a version without horizontal flip. Unzip it to `data/roboflow/`.

## 2. Record your own frames
```bash
python scripts/collect.py
```
Press `1`–`6` to pick a sign, then `SPACE` to start/stop saving. Get 150–250 frames per sign: move closer/further and left/right, use 2 lighting setups and different shirts. For moving signs (hello, thank you, please), hold or repeat the most typical pose. Press `0` for **background** (no sign, ~100 frames). These negatives cut false boxes.

## 3. Auto-label
```bash
python scripts/autolabel.py
```
MediaPipe finds your hands and writes the YOLO boxes. Open `data/own/preview_*.jpg`. If a box is clearly wrong, delete that frame from `data/raw/<sign>/` and run the command again.

## 4. Merge → zip
```bash
python scripts/merge_dataset.py --zip                            # your own frames only
python scripts/merge_dataset.py --roboflow data/roboflow --zip   # with a public dataset
```
It prints a table of images per class and split, and writes `data/merged.zip`.

## 5. Train in Google Colab
Open `notebooks/train_colab.ipynb` in Colab (File → Upload notebook), set **Runtime → T4 GPU**, and run all cells. Upload `merged.zip` when it asks. Training takes ~15–40 min. Check **mAP50 on your own frames** (aim ≥ 0.85) and the confusion matrix. The last cell downloads `best.pt`: put it in `models/best.pt`.

## 6. Go live and record
```bash
python scripts/live.py
```
`r` starts/stops recording to `output/sign_*.mp4` (1080×1080, 30 fps, without the FPS/help text). Use `c` to clear the word strip, `h` to hide help, `q` to quit.
Tip: `python scripts/live.py --model yolo11n.pt` runs the stock model (people/objects), so you can check the camera and overlay before your model is trained.

## If a sign is weak
Record ~100 more frames of it and run steps 3–4 again. In the notebook, change `YOLO("yolo11n.pt")` to your previous `best.pt` and use `epochs=25`.

## Filming tips for LinkedIn
Use light from the front (a window facing you), a plain background, and keep the hands inside the frame and away from your face. Sign each word 2–3 times, slowly, and keep the clip 20–40 s. LinkedIn takes the MP4 as it is. Add a caption about what you built (YOLO11n, Roboflow + your own data, Colab training, real time on Apple Silicon).
