import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
import joblib

data = []
labels = []

for gesture in os.listdir("gestures"):
    folder = os.path.join("gestures", gesture)
    for file in os.listdir(folder):
        img_path = os.path.join(folder, file)
        img = cv2.imread(img_path, 0)
        if img is None:
            continue
        img = cv2.resize(img, (100, 100))
        data.append(img.flatten())
        labels.append(gesture)

print(f"Total samples loaded: {len(data)}")

if len(data) < 2:
    print("Not enough data to train the model. Add more gesture images.")
    exit()

X_train, X_test, y_train, y_test = train_test_split(data, labels, test_size=0.2)

model = SVC(kernel='linear')
model.fit(X_train, y_train)

print("Model Accuracy:", model.score(X_test, y_test))
joblib.dump(model, "gesture_model.pkl")
print("Model saved to gesture_model.pkl")