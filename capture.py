import cv2
import os

gesture_name = "victory"  # change this gesture to train
save_dir = os.path.join("gestures", gesture_name)

if not os.path.exists(save_dir):
    os.makedirs(save_dir)

cap = cv2.VideoCapture(0)
count = 0

while True:
    ret, frame = cap.read()

    if not ret:
        continue

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (100, 100))

    cv2.imshow("Capture - Press 'c' to Capture | 'q' to Quit", resized)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('c'):
        save_path = os.path.join(save_dir, f"{count}.jpg")
        cv2.imwrite(save_path, resized)
        print(f"Saved: {save_path}")
        count += 1

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()