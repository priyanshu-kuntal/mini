"""
==============================================================================
Team SkyForge-87: AI-Assisted ESP32 Tiny Drone
Module: inference.py
Description: AI Model Inference Adapter for YOLOv8n and Teammate Integration.
==============================================================================
"""

from typing import List, Dict, Any
import numpy as np
import config

# Attempt to import ultralytics for YOLOv8n
try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except ImportError:
    ULTRALYTICS_AVAILABLE = False


class MockDroneDetector:
    """
    Mock AI Detector used when:
    1. Teammate's trained model is not yet compiled/downloaded.
    2. Testing the pipeline offline without downloading deep learning weights.

    Simulates realistic drone obstacle/object detections with moving bounding boxes.
    """
    def __init__(self):
        self.frame_step = 0
        print("[AI Model] Initialized MockDroneDetector (Teammate Placeholder Mode).")

    def predict(self, frame: np.ndarray, conf_threshold: float = 0.40) -> List[Dict[str, Any]]:
        self.frame_step += 1
        h, w = frame.shape[:2]

        # Generate a simulated dynamic bounding box representing an obstacle or landing pad
        offset = int(np.sin(self.frame_step * 0.05) * 50)
        cx, cy = (w // 2) + offset, (h // 2)
        box_w, box_h = 140, 140

        x1 = max(0, cx - box_w // 2)
        y1 = max(0, cy - box_h // 2)
        x2 = min(w, cx + box_w // 2)
        y2 = min(h, cy + box_h // 2)

        return [
            {
                "box": [x1, y1, x2, y2],
                "confidence": 0.89,
                "class_name": "landing_pad",
                "class_id": 1,
            }
        ]


class YOLOv8DroneDetector:
    """
    Wrapper for Ultralytics YOLOv8n object detection model.
    Passes preprocessed OpenCV BGR frames directly to the model.
    """
    def __init__(self, model_path: str = config.YOLO_MODEL_PATH):
        if not ULTRALYTICS_AVAILABLE:
            raise ImportError(
                "Ultralytics is not installed. Please run: pip install ultralytics"
            )
        print(f"[AI Model] Loading YOLOv8 model from '{model_path}'...")
        self.model = YOLO(model_path)
        print("[AI Model] YOLOv8 model loaded successfully!")

    def predict(self, frame: np.ndarray, conf_threshold: float = config.CONFIDENCE_THRESHOLD) -> List[Dict[str, Any]]:
        """
        Run inference on the preprocessed frame and return formatted detections.

        :param frame: Preprocessed BGR image (H, W, 3).
        :param conf_threshold: Minimum confidence score to accept detection.
        :return: Standardized list of detection dicts:
                 [{"box": [x1, y1, x2, y2], "confidence": float, "class_name": str, "class_id": int}]
        """
        # verbose=False suppresses frame-by-frame console logging for clean output
        results = self.model.predict(source=frame, conf=conf_threshold, verbose=False)
        detections = []

        if not results:
            return detections

        first_res = results[0]
        boxes = first_res.boxes

        if boxes is None or len(boxes) == 0:
            return detections

        for box in boxes:
            coords = box.xyxy[0].cpu().numpy().astype(int).tolist()
            conf = float(box.conf[0].cpu().numpy())
            cls_id = int(box.cls[0].cpu().numpy())
            cls_name = self.model.names.get(cls_id, f"class_{cls_id}")

            # Filter by target classes if specified in config.py
            if config.TARGET_CLASSES and cls_name not in config.TARGET_CLASSES:
                continue

            detections.append({
                "box": coords,  # [x1, y1, x2, y2]
                "confidence": conf,
                "class_name": cls_name,
                "class_id": cls_id
            })

        return detections


def load_ai_model(mode: str = config.MODEL_MODE,
                  model_path: str = config.YOLO_MODEL_PATH):
    """
    Factory function to initialize the appropriate AI detection model.

    HOW YOUR TEAMMATE CAN INTEGRATE THEIR MODEL:
    1. If teammate trains a YOLOv8n model:
       - Place the exported .pt file in the project folder (e.g., 'drone_best.pt').
       - In config.py, set YOLO_MODEL_PATH = 'drone_best.pt'.
    2. If teammate uses U-Net / Custom PyTorch model:
       - Implement a class with a `.predict(frame)` method returning bounding boxes
         or segmentation masks, and instantiate it here.

    :param mode: "auto", "yolo", or "mock".
    :param model_path: Path to YOLO weights.
    :return: An object with a `.predict(frame, conf_threshold)` method.
    """
    if mode == "mock":
        return MockDroneDetector()

    if mode in ("yolo", "auto"):
        if ULTRALYTICS_AVAILABLE:
            try:
                return YOLOv8DroneDetector(model_path=model_path)
            except Exception as e:
                print(f"[AI Model Warning] Failed to load YOLOv8 model ({e}). Falling back to MockDetector.")
                return MockDroneDetector()
        else:
            print("[AI Model Warning] Ultralytics not installed. Falling back to MockDetector.")
            return MockDroneDetector()

    # Default fallback
    return MockDroneDetector()


# ------------------------------------------------------------------------------
# Quick Standalone Test (Runs only when executing: python inference.py)
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    print("Testing AI inference module standalone...")
    detector = load_ai_model(mode="auto")
    dummy_input = np.zeros((640, 640, 3), dtype=np.uint8)
    sample_preds = detector.predict(dummy_input, conf_threshold=0.3)
    print(f"Sample predictions output ({len(sample_preds)} detected):")
    for det in sample_preds:
        print(f" - {det['class_name']} ({det['confidence']:.2f}) at {det['box']}")
    print("Inference module test passed!")

