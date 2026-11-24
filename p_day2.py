import cv2, csv, os, time
import numpy as np
from datetime import datetime

SOURCE = "test_images"   # folder, ya 0 (webcam), ya "test.mp4"
USE_CLAHE = False         # CLAHE on/off test ke liye True/False badlo
EVERY_N = 3              # video/webcam mein har 3rd frame pe model chalao

try:
    from predict import predict, load_model
    load_model("best_model.pth")
    print("Model loaded")
except Exception as e:
    print("Model nahi mila, dummy mode:", e)
    def predict(frame):
        out = frame.copy()
        cv2.putText(out, "DUMMY", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        return out, 0.0

from preprocess import enhance

is_folder = isinstance(SOURCE, str) and os.path.isdir(SOURCE)
if is_folder:
    EVERY_N = 1
    def frames():
        for f in sorted(os.listdir(SOURCE)):
            img = cv2.imread(os.path.join(SOURCE, f))
            if img is not None:
                yield img
    gen = frames()
else:
    cap = cv2.VideoCapture(SOURCE)
    if not cap.isOpened():
        raise SystemExit(f"ERROR: source open nahi hua: {SOURCE}")
    def frames():
        while True:
            ok, fr = cap.read()
            if not ok:
                return
            yield fr
    gen = frames()

os.makedirs("results", exist_ok=True)
new_log = not os.path.exists("results_log.csv")
logf = open("results_log.csv", "a", newline="")
w = csv.writer(logf)
if new_log:
    # Updated header with frame_no and is_inference
    w.writerow(["timestamp", "source", "clahe", "frame_no", "is_inference", "latency_ms", "confidence", "file"])

n, last = 0, None
for frame in gen:
    n += 1
    frame = cv2.resize(frame, (320, 240))
    
    # Check if real inference should run on this frame
    is_inference = (last is None or n % EVERY_N == 0)

    if is_inference:
        # Task 3a: Start latency timer BEFORE enhance() to include CLAHE time
        t0 = time.perf_counter()
        inp = enhance(frame) if USE_CLAHE else frame
        out, conf = predict(inp)
        ms = (time.perf_counter() - t0) * 1000
        last = (out, conf, ms)
    else:
        # Use previous output visual and confidence for skipped frame, but do not repeat latency
        out, conf, _ = last
        ms = None

    show = out.copy()
    
    # Task 3b: Only display latency if inference actually ran on this frame
    if is_inference:
        display_text = f"conf {conf:.2f} | {ms:.0f} ms"
    else:
        display_text = f"conf {conf:.2f} | (skipped)"

    cv2.putText(show, display_text, (5, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.imshow("Original | Result", np.hstack([frame, show]))

    key = cv2.waitKey(1000 if is_folder else 1)
    if key == ord('s'):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        fn = f"results/{ts}.jpg"
        cv2.imwrite(fn, show)
        
        # Task 3c: Log frame_no, is_inference, and do not repeat stale latency for skipped frames
        log_latency = round(ms, 1) if is_inference else ""
        w.writerow([ts, SOURCE, USE_CLAHE, n, is_inference, log_latency, round(conf, 3), fn])
        logf.flush()
        print(f"Saved: {fn} (frame={n}, is_inference={is_inference})")
    elif key == 27:
        break

logf.close()
cv2.destroyAllWindows()
