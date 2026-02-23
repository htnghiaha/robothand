# train_model.py
import cv2
import os
import numpy as np
import joblib

from extract_features import extract_features_from_binary
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

DATASET_DIR = "dataset"

X = []
y = []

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

X = np.array(X)
y = np.array(y)

# ===== BƯỚC 3: CHUẨN HOÁ =====
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ===== BƯỚC 4: TRAIN + TEST =====
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = SVC(
    kernel='rbf',
    C=10,
    gamma='scale'
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print("Accuracy:", acc)

joblib.dump(model, "svm_model.pkl")
joblib.dump(scaler, "scaler.pkl")
