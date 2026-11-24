from ultralytics import YOLO
import cv2, time, csv

SOURCE = "test.mp4"          # 0 = webcam. Video ke liye: "test.mp4"
SIZES = [320, 256, 480, 640]
N_FRAMES = 100        # har size pe kitne frames naapne hain

model = YOLO("yolov8n.pt")
rows = []

for size in SIZES:
    cap = cv2.VideoCapture(SOURCE)
    times, count = [], 0
    while count < N_FRAMES:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        model.track(frame, classes=[0], conf=0.4, persist=True,
                    imgsz=size, verbose=False)
        times.append(time.perf_counter() - t0)
        count += 1
    cap.release()

    if times:
        avg_ms = 1000 * sum(times) / len(times)
        fps = 1000 / avg_ms
        rows.append([size, len(times), round(avg_ms, 1), round(fps, 1)])
        print(f"imgsz={size}: {avg_ms:.1f} ms/frame, {fps:.1f} FPS")

with open("day2_results.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["imgsz", "frames", "latency_ms", "fps"])
    w.writerows(rows)
print("Saved: day2_results.csv")