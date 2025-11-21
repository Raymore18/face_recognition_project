
import os
import cv2
import numpy as np
import json

DATASET_DIR = "dataset"
MODELS_DIR = "models"
MODEL_PATH = os.path.join(MODELS_DIR, "lbph_model.yml")
LABELS_PATH = os.path.join(MODELS_DIR, "labels.json")

def load_dataset(dataset_dir):
    images = []
    labels = []
    label_map = {}      # name -> id
    id_map = {}         # id -> name
    next_id = 0

    for name in sorted(os.listdir(dataset_dir)):
        person_dir = os.path.join(dataset_dir, name)
        if not os.path.isdir(person_dir):
            continue
        if name not in label_map:
            label_map[name] = next_id
            id_map[next_id] = name
            next_id += 1

        for fname in os.listdir(person_dir):
            if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            path = os.path.join(person_dir, fname)
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            # ensure consistent size
            img = cv2.resize(img, (200, 200))
            images.append(img)
            labels.append(label_map[name])

    return images, np.array(labels, dtype=np.int32), id_map

def main():
    if not os.path.isdir(DATASET_DIR):
        raise RuntimeError(f"Dataset directory '{DATASET_DIR}' not found. Run collect_faces.py first.")

    images, labels, id_map = load_dataset(DATASET_DIR)
    if len(images) == 0:
        raise RuntimeError("No training images found. Add images to dataset/NAME folders.")

    os.makedirs(MODELS_DIR, exist_ok=True)

    # Create and train LBPH recognizer
    recognizer = cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8, grid_x=8, grid_y=8)
    recognizer.train(images, labels)
    recognizer.save(MODEL_PATH)

    # Save label map
    with open(LABELS_PATH, "w", encoding="utf-8") as f:
        json.dump(id_map, f, indent=2, ensure_ascii=False)

    print(f"[INFO] Trained model saved to {MODEL_PATH}")
    print(f"[INFO] Labels saved to {LABELS_PATH}")

if __name__ == "__main__":
    main()
