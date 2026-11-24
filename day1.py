from ultralytics import YOLO
import cv2

model = YOLO("yolov8n.pt")   # pehli baar chalane pe model apne aap download hoga (~6 MB)
cap = cv2.VideoCapture(0)    # 0 = laptop ka webcam

while True:
    ok, frame = cap.read()
    if not ok:
        break
    results = model.track(frame, classes=[0], conf=0.4,
                          persist=True, imgsz=320, verbose=False)
    cv2.imshow("Plan B - Person Tracking", results[0].plot())
    if cv2.waitKey(1) == 27:   # ESC dabao to band
        break

cap.release()
cv2.destroyAllWindows()