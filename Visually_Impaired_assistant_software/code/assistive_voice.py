#!/usr/bin/env python3
"""
Assistive Tool for the Visually Impaired
----------------------------------------
- Uses YOLOv5 (CPU) for real-time object detection from webcam.
- Provides spoken audio alerts via pyttsx3.
- No video display (voice-only mode).

Authors: CV Group 8
"""
# 1st step is install a libraries as give in the "LIbraries.installation&tool.usage_guide. Create environment" file
# import needed libraries
import time
import cv2
import pyttsx3
from ultralytics import YOLO  


def speak(text, engine):
    """Speak text synchronously."""
    engine.say(text)
    engine.runAndWait()


def main():
    # Load YOLOv5 on CPU
    print("[INFO] Loading YOLOv5 on CPU...")
    model = YOLO("yolov5s.pt")  

    # Setup text-to-speech
    engine = pyttsx3.init()
    engine.setProperty("rate", 180)  # words per minute
    engine.setProperty("volume", 1.0)  # max volume

    # Open webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        return

    print("[INFO] Running... Press CTRL+C to stop.")
    last_spoken = {}
    cooldown = 3.0  # seconds between repeating same alert

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                continue

            # Run inference Ultralytics format
            results = model(frame, verbose=False)

            now = time.time()
            for result in results:
                boxes = result.boxes.xyxy.cpu().numpy()  # bounding boxes
                confs = result.boxes.conf.cpu().numpy()  # confidence
                classes = result.boxes.cls.cpu().numpy()  # class IDs

                for cls in classes:
                    label = model.names[int(cls)]

                    # Cooldown to avoid repeating too often
                    if label not in last_spoken or (now - last_spoken[label]) > cooldown:
                        speak(f"{label} ahead", engine)
                        last_spoken[label] = now

            # Small sleep to reduce CPU usage
            time.sleep(0.1)

    except KeyboardInterrupt:
        print("\n[INFO] Stopped by user.")
    finally:
        cap.release()


if __name__ == "__main__":
    main()




