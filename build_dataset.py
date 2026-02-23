import cv2
import os
from extract_features import extract_features_from_binary

X = []
y = []

DATASET_DIR = "dataset"

for label in range(6):
    folder = os.path.join(DATASET_DIR, str(label))

    for file in os.listdir(folder):
        path = os.path.join(folder, file)

        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        _, img = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)

        features = extract_features_from_binary(img)
        if features is None:
            continue

        X.append(features)
        y.append(label)

print("Total samples:", len(X))
print("Feature length:", len(X[0]))
