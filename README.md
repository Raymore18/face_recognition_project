
# Simple Real‑Time Face Recognition (OpenCV + LBPH)

This project shows how to **collect face samples**, **train a recognizer**, and **recognize faces** in real time using a webcam.
It uses only OpenCV (no dlib), so it's relatively lightweight and works on Windows/macOS/Linux (including Kali) with Python 3.9+.

> **Ethics & consent:** Only record and use people's faces with their informed consent. Do **not** attempt to trick anyone into providing biometric data.

## Features
- Face collection with automatic face detection & cropping
- LBPH face recognizer (OpenCV) with model save/load
- Real-time recognition with labels and confidence
- Works with external or built-in webcams

## Requirements
- Python 3.9+
- Packages: `opencv-python`, `numpy`
  ```bash
  pip install opencv-python numpy
  ```

## Project Structure
```
face_recognition_lbph_project/
  collect_faces.py
  train_recognizer.py
  recognize_realtime.py
  README.md
  dataset/                # auto-created; subfolders per person
  models/                 # auto-created; trained model + labels.json
```
- **dataset/** will contain subfolders per person, e.g. `dataset/Dad/` with face images.
- **models/** will contain `lbph_model.yml` and `labels.json` after training.

## 1) Collect face images
Collect samples for each person (aim for 50–150 images with varied lighting/angles).

```bash
python collect_faces.py --person "Dad" --num 120 --camera 0
```
Options:
- `--person`  Person's label (subfolder name under `dataset/`).
- `--num`     Target number of images (default 100).
- `--camera`  Camera index (0 default).

**Controls:** Press `q` to quit early. Detected face crops are saved automatically.

## 2) Train the recognizer
Once you have at least one labeled folder with images under `dataset/`, train the model:

```bash
python train_recognizer.py
```
Outputs:
- `models/lbph_model.yml` (trained model)
- `models/labels.json` (maps numeric IDs to names)

## 3) Run real-time recognition
Start webcam recognition. Names will appear above detected faces.

```bash
python recognize_realtime.py --camera 0 --threshold 65
```
- `--camera`: Which camera to use.
- `--threshold`: Confidence threshold (lower is **more strict**). Typical range: 50–85.
  - If you see wrong matches, **lower** the threshold (e.g., 60).
  - If it misses true matches, **raise** the threshold (e.g., 80).

**Controls:** Press `q` to quit.

## Tips for better accuracy
- Gather samples with different angles, expressions, distances, and lighting.
- Ensure only one face fills ~200x200 px during collection for clean crops.
- Avoid sunglasses or hats during collection.
- Re-train after adding more/better images.

## Troubleshooting
- If no camera is found, try `--camera 1` or `2`.
- If OpenCV can't find the Haar cascade, the script uses `cv2.data.haarcascades` path.
- On Linux, you might need `sudo apt install ffmpeg libsm6 libxext6` for video display.
- If recognition is poor, collect more images or adjust `--threshold`.

## License
MIT for code here. Haar cascade from OpenCV is BSD-licensed.
