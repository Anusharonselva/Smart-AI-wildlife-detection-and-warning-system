Human–wildlife conflict is a serious problem in forest-border and rural areas.
Wild animals like elephants, leopards, and wild boars often enter villages and roads.
These incidents cause accidents, crop damage, and loss of human and animal lives.
Traditional monitoring methods are manual and cannot provide early warnings.
The Smart AI Wildlife Detection and Warning System uses AI-based cameras to detect animals in real time.
When an animal is detected, instant alerts are sent to forest officers.
At the same time, warning messages or sirens alert nearby people to stay in safe areas.
Early detection helps prevent accidents and reduces human–wildlife conflict.

## Challenges of the Project
Detecting animals accurately in low-light and bad weather conditions.
Handling different animal sizes, shapes, and movements.
Limited availability of labeled wildlife datasets.
Avoiding false alerts caused by shadows or moving objects.
Real-time processing with limited hardware resources.
## Objectives of the Project
To develop an AI-based system for wildlife detection.
To provide early warnings to prevent accidents and loss of life.
To improve response time for forest authorities.
To enhance public safety near forest areas.
To support wildlife conservation using technology.
## Scope
Focus on using AI and Computer Vision for real-time wildlife detection.
Develop a deep learning model (YOLO/CNN) to identify wild animals from live camera feeds.
Provide instant alerts to forest officers when animals are detected.
Warn nearby people through sirens or mobile notifications to stay in safe areas.
Improve response time and reduce human–wildlife conflict incidents.
## Target Audience
Forest Department officials
Wildlife conservation authorities
People living near forest-border areas
Local administration and safety agencies
## Deliverables
A trained and tested AI-based wildlife detection model.
A real-time detection system using live camera input.
Alert generation module for forest officers and public warnings.

## Inclusions
Wildlife image and video data collection from datasets and camera traps.
Image preprocessing and data augmentation.
Development of animal detection models using YOLO/CNN.
Integration of live camera feed with the AI model.
Alert system using siren or mobile notification.
Storage of detection data for future analysis.
## Exclusions
No prediction of animal behavior or movement patterns.
No direct animal tracking using GPS collars.
No manual intervention in detection process.

## Data
Use of publicly available wildlife image and video datasets.
Live video feed captured from installed cameras.
Preprocessing of data to improve detection accuracy.
## Limitations
Detection accuracy may vary due to lighting and weather conditions.
Limited dataset for certain animal species.
Performance depends on camera quality and placement.
## Model Generalizability
The model may perform differently in new environments or unseen forest areas.
Additional training data may be required for better generalization.

## Architecture Diagram/Flow

<img width="1110" height="740" alt="image" src="https://github.com/user-attachments/assets/dd6086b3-9edf-4dc1-9254-199b8be2c7dd" />

## Important Code segments
```
 //alert.py//
import datetime
def send_alert(animal_name, confidence):
    time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    message = f"""
WILDLIFE ALERT
Animal Detected: {animal_name}
Confidence: {confidence:.2f}
Time: {time}
"""
    print(message)
 # Save alert to log file
   with open("alerts_log.txt", "a", encoding="utf-8") as file:
        file.write(message + "\n")


```
## App.py
```
from ultralytics import YOLO
import cv2
import numpy as np
from alert import send_alert
import winsound
import os
# ---------------- STATES ----------------
sound_playing = False
alert_sent = False
# ---------------- LOAD MODEL ----------------
model = YOLO("yolov8n.pt")
# ---------------- DANGEROUS ANIMALS ----------------
DANGEROUS_ANIMALS = [
    "elephant", "bear", "zebra", "giraffe", "cow", "horse"
]
# ---------------- REAL-TIME CAMERA ----------------
cap = cv2.VideoCapture(0)  #  0 = default webcam
if not cap.isOpened():
    print(" Error: Camera not accessible")
    exit()
# ---------------- SIREN FILE ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SIREN_FILE = os.path.join(BASE_DIR, "siren.wav")
```
```
if not os.path.exists(SIREN_FILE):
    print(" siren.wav not found in project folder!")
confidence_threshold = 0.6
print(" REAL-TIME Wildlife Detection Started")
print(" Camera ON")
print(" Press ESC to stop")
# ---------------- MAIN LOOP ----------------
while True:
    ret, frame = cap.read()
    if not ret:
        print(" Camera frame not received")
        break
    danger_detected = False
    # YOLO detection (real-time)
    results = model(frame, stream=True)
    for r in results:
        boxes = r.boxes
        names = r.names
        for box in boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            if conf < confidence_threshold:
                continue

            label = names[cls_id]
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            color = (0, 0, 255) if label in DANGEROUS_ANIMALS else (0, 255, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame,
                f"{label} {conf:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )
            # ---------------- DANGER DETECTED ----------------
            if label in DANGEROUS_ANIMALS:
                danger_detected = True
                cv2.putText(
                    frame,
                    " WARNING: DANGEROUS ANIMAL!",
                    (40, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    3)
             
                #  START CONTINUOUS SIREN
                if not sound_playing and os.path.exists(SIREN_FILE):
                    winsound.PlaySound(
                        SIREN_FILE,
                        winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_LOOP
                    )
                    sound_playing = True
                #  SEND ALERT ONLY ONCE
                if not alert_sent:
                    send_alert(label, conf)
                    alert_sent = True
    # ---------------- STOP SIREN ----------------
    if sound_playing and not danger_detected:
        winsound.PlaySound(None, winsound.SND_PURGE)
        sound_playing = False
        alert_sent = False
    cv2.imshow("Smart AI Wildlife Detection (REAL-TIME)", frame)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC
        break
# ---------------- CLEANUP ----------------
cap.release()
cv2.destroyAllWindows()
winsound.PlaySound(None, winsound.SND_PURGE)

             
```
## Output
<img width="774" height="403" alt="image" src="https://github.com/user-attachments/assets/28d07ed2-7e6f-47ca-8a09-4d8e5faf4344" />








