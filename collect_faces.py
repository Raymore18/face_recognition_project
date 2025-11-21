
import os
import cv2
import argparse
from datetime import datetime

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def main():
    parser = argparse.ArgumentParser(description="Collect face images for a given person label.")
    parser.add_argument("--person", required=True, help="Person label (e.g., 'Dad').")
    parser.add_argument("--num", type=int, default=100, help="Number of face images to collect (default: 100).")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0).")
    parser.add_argument("--dataset_dir", default="dataset", help="Dataset root directory (default: dataset).")
    args = parser.parse_args()

    # Create output folder: dataset/{person}
    out_dir = os.path.join(args.dataset_dir, args.person)
    ensure_dir(out_dir)

    # Load face detector (Haar cascade)
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        raise RuntimeError(f"Failed to load Haar cascade from {cascade_path}")

    # Open camera
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera}")

    count = 0
    print(f"[INFO] Collecting up to {args.num} images for '{args.person}'. Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Failed to read from camera. Exiting.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))

        for (x, y, w, h) in faces:
            # Draw rectangle for visual feedback
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # Crop & save face region (grayscale)
            face_roi = gray[y:y + h, x:x + w]
            face_resized = cv2.resize(face_roi, (200, 200))

            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filename = os.path.join(out_dir, f"{args.person}_{ts}_{count:04d}.png")
            cv2.imwrite(filename, face_resized)
            count += 1

            # Stop if we reached desired count
            if count >= args.num:
                break

        cv2.putText(frame, f"Person: {args.person}  Collected: {count}/{args.num}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("Collecting Faces - Press 'q' to Quit", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or count >= args.num:
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"[INFO] Saved {count} images to {out_dir}")

if __name__ == "__main__":
    main()
