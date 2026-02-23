import cv2
import os
import time
import numpy as np

# ========= CONFIG =========
DATASET_DIR = "dataset"
IMG_SIZE = 200

ROI_X, ROI_Y, ROI_W, ROI_H = 200, 120, 200, 200

for i in range(6):
    os.makedirs(os.path.join(DATASET_DIR, str(i)), exist_ok=True)

cap = cv2.VideoCapture(0)

count = [0]*6

print("""
PHÍM BẤM:
0 → 0 ngón
1 → 1 ngón
2 → 2 ngón
3 → 3 ngón
4 → 4 ngón
5 → 5 ngón
q → thoát

BẤM SỐ → LƯU ẢNH NGAY
""")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    roi = frame[ROI_Y:ROI_Y+ROI_H, ROI_X:ROI_X+ROI_W]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7,7), 0)

    _, thresh = cv2.threshold(
        blur, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    thresh = cv2.resize(thresh, (IMG_SIZE, IMG_SIZE))

    # ===== TÍNH TỶ LỆ TAY (CHỈ ĐỂ HIỂN THỊ) =====
    white_pixels = np.count_nonzero(thresh == 255)
    hand_ratio = white_pixels / thresh.size

    # ===== HIỂN THỊ =====
    cv2.rectangle(frame,
                  (ROI_X, ROI_Y),
                  (ROI_X+ROI_W, ROI_Y+ROI_H),
                  (0,255,0), 2)

    cv2.putText(frame,
                f"Hand ratio: {hand_ratio:.2f}",
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    cv2.imshow("Camera", frame)
    cv2.imshow("Binary Hand", thresh)

    key = cv2.waitKey(1) & 0xFF

    # ===== BẤM SỐ → LƯU NGAY =====
    if ord('0') <= key <= ord('5'):
        label = key - ord('0')
        filename = f"{count[label]:04d}.png"
        path = os.path.join(DATASET_DIR, str(label), filename)

        cv2.imwrite(path, thresh)
        count[label] += 1

        print(f"Saved: {path}")
        time.sleep(0.2)

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
