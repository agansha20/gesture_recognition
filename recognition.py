# recognize_gesture.py

import cv2
import joblib
import numpy as np

model = joblib.load("gesture_model.pkl")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    roi = frame[100:300, 100:300]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    _, thresh = cv2.threshold(blur, 70, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    resized = cv2.resize(thresh, (100, 100)).flatten().reshape(1, -1)
    pred = model.predict(resized)[0]

    cv2.putText(frame, f"Gesture: {pred}", (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.rectangle(frame, (100, 100), (300, 300), (255, 0, 0), 2)

    cv2.imshow("Threshold", thresh)
    cv2.imshow("Real-Time Gesture", frame)

    if cv2.waitKey(1) == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()