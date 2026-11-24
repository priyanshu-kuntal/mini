"""
==============================================================================
Team SkyForge-87: AI-Assisted ESP32 Tiny Drone
Module: camera.py
Description: Video frame acquisition supporting laptop webcam and ESP32-CAM.
==============================================================================
"""

import sys
import time
import cv2
import config


def is_stream_url(source) -> bool:
    """
    Check if the camera source is a network URL (ESP32-CAM MJPEG/HTTP/RTSP)
    or a local USB/integrated webcam index.

    :param source: Integer (webcam index) or string (URL / IP / file path).
    :return: True if source is a URL string, False otherwise.
    """
    if isinstance(source, str):
        source_lower = source.strip().lower()
        return source_lower.startswith(("http://", "https://", "rtsp://"))
    return False


def get_source_description(source) -> str:
    """
    Return a human-readable description of the active video source.
    Useful for drone telemetry HUD and console logs.
    """
    if is_stream_url(source):
        return f"ESP32-CAM Stream ({source})"
    return f"Laptop Webcam (Device Index: {source})"


def initialize_camera(source=config.CAMERA_SOURCE,
                      width=config.CAPTURE_WIDTH,
                      height=config.CAPTURE_HEIGHT,
                      buffer_size=config.BUFFER_SIZE) -> cv2.VideoCapture:
    """
    Initialize and configure the video capture device.

    Senior Engineer Note for Windows & ESP32:
    - On Windows, passing cv2.CAP_DSHOW for local webcams bypasses the slow
      Media Foundation initialization, opening the camera in milliseconds.
    - For ESP32-CAM streams (HTTP/MJPEG), CAP_DSHOW is omitted to let OpenCV
      use FFmpeg network streaming protocols.
    - Setting cv2.CAP_PROP_BUFFERSIZE to 1 ensures the capture pipeline does not
      queue obsolete frames, giving real-time, low-latency drone telemetry.

    :param source: Camera index (int) or stream URL (str).
    :param width: Target capture width in pixels.
    :param height: Target capture height in pixels.
    :param buffer_size: Size of internal frame buffer (1 for lowest latency).
    :return: An active cv2.VideoCapture object.
    """
    print(f"[Camera] Initializing video source: {get_source_description(source)}...")

    # Determine backend API
    is_url = is_stream_url(source)

    if not is_url and sys.platform.startswith("win"):
        # Use DirectShow backend on Windows for fast USB/webcam startup
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
    else:
        # Standard backend for Linux/Mac or network streams
        cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        err_msg = (
            f"[Camera Error] Could not open video source: {source}.\n"
            f"Troubleshooting tips:\n"
            f" 1. If using Laptop Webcam (0): Ensure another app (Zoom, Teams, Camera app) is not using it.\n"
            f" 2. If using ESP32-CAM: Ensure your laptop is connected to the drone's Wi-Fi network\n"
            f"    and verify the IP address (e.g., http://192.168.4.1/stream) in your browser.\n"
        )
        raise RuntimeError(err_msg)

    # Configure hardware capture properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    # Minimize internal frame buffer to avoid frame lag on live drone feed
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, buffer_size)
    except Exception:
        pass  # Some webcam drivers ignore buffer size property

    # Retrieve actual hardware settings
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)

    print(f"[Camera] Connected successfully! Resolution: {actual_w}x{actual_h} | Reported FPS: {actual_fps:.1f}")
    return cap


def read_frame(cap: cv2.VideoCapture):
    """
    Capture a single frame from the video stream.

    :param cap: Active cv2.VideoCapture object.
    :return: Tuple (success: bool, frame: np.ndarray or None).
    """
    if cap is None or not cap.isOpened():
        return False, None

    success, frame = cap.read()
    if not success or frame is None:
        return False, None

    return True, frame


def release_camera(cap: cv2.VideoCapture) -> None:
    """
    Safely release the camera hardware resource and destroy any OpenCV windows.
    Always call this during shutdown to prevent webcam lockup on Windows.

    :param cap: cv2.VideoCapture object to release.
    """
    if cap is not None and cap.isOpened():
        print("[Camera] Releasing camera hardware...")
        cap.release()
    cv2.destroyAllWindows()
    print("[Camera] Camera released and OpenCV windows closed.")


# ------------------------------------------------------------------------------
# Quick Standalone Test (Runs only when executing: python camera.py)
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    print("Testing camera acquisition module standalone...")
    try:
        test_cap = initialize_camera(source=config.CAMERA_SOURCE)
        ret, test_frame = read_frame(test_cap)
        if ret:
            print(f"Test frame captured successfully! Shape: {test_frame.shape}")
            cv2.imshow("SkyForge-87 Camera Test - Press Any Key", test_frame)
            cv2.waitKey(2000)
        else:
            print("Failed to read test frame.")
        release_camera(test_cap)
    except Exception as exc:
        print(f"Camera test failed: {exc}")

