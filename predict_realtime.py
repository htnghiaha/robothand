import cv2
import joblib
from step1_preprocess import preprocess
from extract_features import extract_features_from_binary
import serial
import time

# ================= SERIAL =================
ser = serial.Serial("COM4", 9600)
time.sleep(2)

# ================= LOAD MODEL =================
model = joblib.load("svm_model.pkl")
scaler = joblib.load("scaler.pkl")

# ================= CAMERA =================
cap = cv2.VideoCapture(0)

last_pred = -1

# map pred → trạng thái servo
# 1 = duỗi, 0 = gập
finger_map = {
    0: "00000",
    1: "01000",
    2: "01100",
    3: "01110",
    4: "01111",
    5: "11111"
}

while True:
    ret, frame = cap.read()
    if not ret:
        break

    x1, y1, x2, y2 = 150, 150, 350, 350
    roi = frame[y1:y2, x1:x2]

    thresh = preprocess(roi)
    feat = extract_features_from_binary(thresh)

    if feat is not None:
        feat = scaler.transform([feat])
        pred = int(model.predict(feat)[0])

        # ❗ CHỈ GỬI KHI PRED ĐỔI
        if pred != last_pred and pred in finger_map:
            send_str = "$" + finger_map[pred]
            ser.write(send_str.encode())
            print("Send:", send_str)
            last_pred = pred

        cv2.putText(
            frame,
            f"Fingers: {pred}",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    cv2.imshow("Camera", frame)
    cv2.imshow("Threshold", thresh)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
