import cv2
import json
import os
import csv
import pyttsx3
import threading
import random
import smtplib
import ssl
from email.message import EmailMessage
from datetime import datetime

# -----------------------------
# Load labels
# -----------------------------
with open("models/labels.json", "r") as f:
    id_map = {int(k): v for k, v in json.load(f).items()}

# -----------------------------
# Load recognizer
# -----------------------------
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("models/lbph_model.yml")

# -----------------------------
# Haar cascade
# -----------------------------
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# -----------------------------
# Setup logs
# -----------------------------
log_dir = "logs"
os.makedirs(log_dir, exist_ok=True)

today = datetime.now().strftime("%Y-%m-%d")
log_file = os.path.join(log_dir, f"recognition_{today}.csv")

if not os.path.exists(log_file):
    with open(log_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Name", "Confidence", "Timestamp", "Snapshot"])

def log_recognition(name, confidence, snapshot=""):
    with open(log_file, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [name, f"{confidence:.2f}", datetime.now().strftime("%Y-%m-%d %H:%M:%S"), snapshot]
        )

# -----------------------------
# UNKNOWN snapshots
# -----------------------------
unknown_dir = "unknown_faces"
os.makedirs(unknown_dir, exist_ok=True)

def save_unknown_face(image):
    today = datetime.now().strftime("%Y-%m-%d")
    folder = os.path.join(unknown_dir, today)
    os.makedirs(folder, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = os.path.join(folder, f"unknown_{timestamp}.jpg")

    cv2.imwrite(filename, image)
    return filename

# -----------------------------
# Email alert (threaded)
# -----------------------------
EMAIL_SENDER = "onogharemor@gmail.com"
EMAIL_PASSWORD = "fnehiztjcyjzfnbr"   # REPLACE THIS
EMAIL_RECEIVERS = ["toonsmelody@gmail.com"] # You can add more emails here

def send_email_alert(image_path):
    def run_email():
        print(f"[EMAIL] Preparing to send alert for file: {image_path}")
        try:
            subject = "🚨 ALERT: Unknown Person Detected"
            body = f"An unknown person was detected at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}."

            msg = EmailMessage()
            msg["From"] = EMAIL_SENDER
            msg["To"] = ", ".join(EMAIL_RECEIVERS)
            msg["Subject"] = subject
            msg.set_content(body)

            with open(image_path, "rb") as f:
                msg.add_attachment(
                    f.read(),
                    maintype="image",
                    subtype="jpeg",
                    filename=os.path.basename(image_path)
                )

            context = ssl.create_default_context()

            with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=context) as smtp:
                smtp.login(EMAIL_SENDER, EMAIL_PASSWORD)
                smtp.send_message(msg)

            print("[EMAIL] ✔ Alert sent successfully.")
        except Exception as e:
            print("[EMAIL] ❌ Failed to send email:", e)

    threading.Thread(target=run_email, daemon=True).start()

# -----------------------------
# Text-to-Speech (threaded)
# -----------------------------
def speak(text):
    def run_speech():
        print(f"[TTS] Speaking: {text}")
        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", 160)
            engine.say(text)
            engine.runAndWait()
        except Exception as e:
            print("[TTS] ❌ Failed:", e)

    threading.Thread(target=run_speech, daemon=True).start()

# -----------------------------
# Greetings
# -----------------------------
random_greetings = [
    "Access Granted. Welcome back, {name}.",
    "Hello {name}, you are recognized.",
    "Greetings {name}, access approved.",
    "Nice to see you again, {name}.",
    "Welcome {name}, entry granted.",
    "Good to have you back, {name}.",
    "Recognition successful, enjoy your day {name}.",
    "Hello {name}, system confirms your identity.",
    "You look sharp today, {name}.",
    "Identity verified. Proceed, {name}.",
    "All clear. Access open for {name}.",
]

def get_time_greeting(name):
    hour = datetime.now().hour
    if 5 <= hour < 12:
        return f"Good morning {name}."
    elif 12 <= hour < 18:
        return f"Good afternoon {name}."
    elif 18 <= hour < 22:
        return f"Good evening {name}."
    else:
        return f"It’s late, {name}. Entry granted."

unknown_alert = "Access Denied. Unknown person detected."

# -----------------------------
# Track visible faces
# -----------------------------
currently_visible = set()

# -----------------------------
# Camera loop
# -----------------------------
cap = cv2.VideoCapture(0)
print("Press 'q' to quit.")

THRESHOLD = 70

while True:
    ret, frame = cap.read()
    if not ret:
        print("[ERROR] Failed to read camera frame.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(80, 80))

    visible_now = set()
    new_faces = []

    for (x, y, w, h) in faces:
        roi = gray[y:y+h, x:x+w]
        roi = cv2.resize(roi, (200, 200))

        label_id, confidence = recognizer.predict(roi)

        if confidence < THRESHOLD:
            name = id_map.get(label_id, "Unknown")
            color = (0, 255, 0)
        else:
            name = "Unknown"
            color = (0, 0, 255)

        visible_now.add(name)

        # Overlay
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, f"{name} ({confidence:.1f})", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        # Handle new recognition event
        if name not in currently_visible:
            if name == "Unknown":
                face_crop = frame[y:y+h, x:x+w]
                snap_path = save_unknown_face(face_crop)
                log_recognition(name, confidence, snap_path)
                send_email_alert(snap_path)
                print("[LOG] Unknown face saved:", snap_path)
            else:
                log_recognition(name, confidence)
                print("[LOG] Recognized:", name)

            new_faces.append(name)

    # Greet new faces
    if new_faces:
        known_faces = [n for n in new_faces if n != "Unknown"]
        if known_faces:
            for name in known_faces:
                greet = random.choice([get_time_greeting(name),
                                       random.choice(random_greetings).format(name=name)])
                speak(greet)

        if "Unknown" in new_faces:
            speak(unknown_alert)

    currently_visible = visible_now

    cv2.imshow("Face Recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
