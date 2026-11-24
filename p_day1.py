import cv2
import numpy as np
import os
from datetime import datetime

os.makedirs("frames_raw", exist_ok=True)
os.makedirs("frames_processed", exist_ok=True)

clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

def enhance(frame):
    """Resize + contrast badhao (CLAHE). Input/output: OpenCV BGR image."""
    frame = cv2.resize(frame, (320, 240))
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)   # brightness alag, color alag
    l, a, b = cv2.split(lab)
    l = clahe.apply(l)                              # sirf brightness channel pe CLAHE
    lab = cv2.merge((l, a, b))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

cap = cv2.VideoCapture(0)   # baad mein ESP32 URL yahan aayega

while True:
    ok, frame = cap.read()
    if not ok:
        break

    before = cv2.resize(frame, (320, 240))
    after = enhance(frame)
    cv2.imshow("Before | After", np.hstack([before, after]))

    key = cv2.waitKey(1)
    if key == ord('s'):                             # 's' dabao to save
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        cv2.imwrite(f"frames_raw/{ts}.jpg", before)
        cv2.imwrite(f"frames_processed/{ts}.jpg", after)
        print("Saved:", ts)
    elif key == 27:                                 # ESC to quit
        break

cap.release()
cv2.destroyAllWindows()