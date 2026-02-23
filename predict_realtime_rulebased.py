import cv2
import numpy as np

cap = cv2.VideoCapture(0)
from collections import deque
import joblib
from extract_features import extract_features_from_binary

model = joblib.load("svm_model.pkl")
scaler = joblib.load("scaler.pkl")

history = deque(maxlen=3)

while True:
    ret, frame = cap.read()
    if not ret:
        break


    from collections import deque

    x1, y1 = 150, 150
    x2, y2 = 350, 350



    # --- VẼ KHUNG ROI TRÊN CAMERA ---
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    cv2.imshow("Camera", frame)


    roi = frame[150:350, 150:350]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)

    _, thresh = cv2.threshold(
        blur, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    features = extract_features_from_binary(thresh)
    if features is not None: features = scaler.transform([features])
    pred = model.predict(features)[0]
    cv2.putText(frame, f"Fingers: {pred}", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("ROI", roi)
    cv2.imshow("Threshold", thresh)
    contours, _ = cv2.findContours(
        thresh,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if len(contours) == 0:
        continue

    hand_contour = max(contours, key=cv2.contourArea)

    draw = roi.copy()
    cv2.drawContours(draw, [hand_contour], -1, (0, 255, 0), 2)
    cv2.imshow("Hand Contour", draw)

    hull = cv2.convexHull(hand_contour)
    cv2.drawContours(draw, [hull], -1, (0, 0, 255), 2)
    cv2.imshow("Contour + Hull", draw)
    hull_idx = cv2.convexHull(hand_contour, returnPoints=False)
    defects = cv2.convexityDefects(hand_contour, hull_idx)
    if defects is not None:
        for i in range(defects.shape[0]):
            s, e, f, d = defects[i, 0]
            start = tuple(hand_contour[s][0])
            end = tuple(hand_contour[e][0])
            far = tuple(hand_contour[f][0])

            cv2.circle(draw, far, 5, (255, 0, 0), -1)

    cv2.imshow("Defects", draw)
    topmost = tuple(hand_contour[hand_contour[:, :, 1].argmin()][0])
    cv2.circle(draw, topmost, 8, (0, 255, 255), -1)
    cv2.imshow("Top Point", draw)
    M = cv2.moments(hand_contour)

    if M["m00"] != 0:
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
    else:
        cx, cy = 0, 0

    cv2.circle(draw, (cx, cy), 7, (0, 255, 255), -1)
    cv2.imshow("Hand Center", draw)
    M = cv2.moments(hand_contour)
    if M["m00"] == 0:
        continue

    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])

    cv2.circle(draw, (cx, cy), 5, (0, 255, 255), -1)  # tâm vàng
    raw_tips = []

    if defects is not None:
        for i in range(defects.shape[0]):
            s, e, f, d = defects[i, 0]

            start = tuple(hand_contour[s][0])
            end = tuple(hand_contour[e][0])
            far = tuple(hand_contour[f][0])

            raw_tips.append(start)
            raw_tips.append(end)
    finger_tips = []

    for (x, y) in raw_tips:
        # 1. Cao hơn tâm
        if y > cy + 10:
            continue

        # 2. Xa tâm bàn tay
        dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        if dist < 0.25 * roi.shape[0]:
            continue

        finger_tips.append((x, y))
    final_tips = []

    for (x, y) in finger_tips:
        too_close = False
        for (fx, fy) in final_tips:
            if np.sqrt((x - fx) ** 2 + (y - fy) ** 2) < 30:
                too_close = True
                break
        if not too_close:
            final_tips.append((x, y))

    finger_tips = final_tips
    for (x, y) in finger_tips:
        cv2.circle(draw, (x, y), 8, (0, 0, 255), -1)
    hull_points = cv2.convexHull(hand_contour, returnPoints=True)
    xs = [p[0][0] for p in hull_points]
    is_right_hand = np.mean(xs) < roi.shape[1] / 2
    thumb_candidates = []

    for p in hull_points:
        x, y = p[0]

        dx = abs(x - cx)
        dy = cy - y  # cao lên là dương
        dist = np.sqrt(dx ** 2 + dy ** 2)

        # 1. Phải lệch ngang rõ
        if dx < 0.4 * roi.shape[1]:
            continue

        # 2. Không quá cao (loại 4 ngón trên)
        if dy > 0.6 * roi.shape[0]:
            continue

        # 3. Phải đủ xa tâm
        if dist < 0.3 * roi.shape[0]:
            continue

        thumb_candidates.append((x, y, dist))
    thumb = None

    if thumb_candidates:
        if is_right_hand:
            thumb = min(thumb_candidates, key=lambda p: p[0])
        else:
            thumb = max(thumb_candidates, key=lambda p: p[0])

    if thumb is not None:
        tx, ty, _ = thumb
        cv2.circle(draw, (tx, ty), 10, (255, 0, 255), -1)  # tím
    if thumb is not None:
        valid = True
        for (fx, fy) in finger_tips:
            if np.sqrt((tx - fx) ** 2 + (ty - fy) ** 2) < 40:
                valid = False
                break

        if valid:
            finger_tips.append((tx, ty))

    cv2.imshow("Finger Tips", draw)
    print("Finger tips:", len(finger_tips))

    # ================== STEP 3.4 FINAL ==================

    labels = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
    finger_states = [0, 0, 0, 0, 0]
    finger_tips_sorted = []

    if len(finger_tips) > 0:
        finger_tips_sorted = sorted(finger_tips, key=lambda p: p[0])

        is_right_hand = np.mean([p[0] for p in finger_tips_sorted]) < roi.shape[1] / 2
        if not is_right_hand:
            finger_tips_sorted = finger_tips_sorted[::-1]
    for i, (x, y) in enumerate(finger_tips_sorted):
        if i >= 5:
            break

        dx = abs(x - cx)
        dy = cy - y  # cao lên là dương

        # NGÓN CÁI
        if i == 0:
            if dx > 0.25 * roi.shape[1]:
                finger_states[i] = 1

        # NGÓN TRỎ
        elif i == 1:
            if dy > 0.30 * roi.shape[0] or dx > 0.15 * roi.shape[1]:
                finger_states[i] = 1

        # NGÓN GIỮA + ÁP ÚT
        elif i in [2, 3]:
            if dy > 0.35 * roi.shape[0]:
                finger_states[i] = 1

        # NGÓN ÚT
        elif i == 4:
            if dy > 0.25 * roi.shape[0] or dx > 0.18 * roi.shape[1]:
                finger_states[i] = 1
    history.append(finger_states)

    stable_state = [
        1 if sum(h[i] for h in history) >= 2 else 0
        for i in range(5)
    ]
    # HIỂN THỊ (KHÔNG BAO GIỜ CRASH)
    for i in range(5):
        cv2.putText(
            draw,
            f"{labels[i]}:{stable_state[i]}",
            (10, 30 + i * 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )









    print("Finger tips:", len(finger_tips))
    print("Finger states:", finger_states)



    cv2.imshow("Final Result", draw)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()
