import cv2
import numpy as np

def extract_features_from_binary(img):
    """
    img: ảnh binary 200x200 (tay = trắng)
    return: list feature
    """

    contours, _ = cv2.findContours(
        img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) == 0:
        return None

    hand = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(hand)

    # 1. area ratio
    area_ratio = area / (img.shape[0] * img.shape[1])

    # convex hull
    hull = cv2.convexHull(hand)
    hull_area = cv2.contourArea(hull)

    # 2. solidity
    solidity = area / hull_area if hull_area != 0 else 0

    # bounding box
    x, y, w, h = cv2.boundingRect(hand)

    # 3. aspect ratio
    aspect_ratio = w / h if h != 0 else 0

    # 4. extent
    rect_area = w * h
    extent = area / rect_area if rect_area != 0 else 0

    # 5. finger count (convexity defects)
    hull_indices = cv2.convexHull(hand, returnPoints=False)
    defects = cv2.convexityDefects(hand, hull_indices)
    # 6. perimeter
    perimeter = cv2.arcLength(hand, True)
    perimeter_ratio = perimeter / (img.shape[0] * 4)

    # 7. circularity
    circularity = 4 * np.pi * area / (perimeter ** 2 + 1e-6)

    finger_count = 0
    if defects is not None:
        for i in range(defects.shape[0]):
            s, e, f, d = defects[i, 0]
            if d > 2000:
                finger_count += 1

    finger_count = min(finger_count + 1, 5)

    return [
        area_ratio,
        solidity,
        aspect_ratio,
        extent,
        finger_count,
        perimeter_ratio,
        circularity
    ]
