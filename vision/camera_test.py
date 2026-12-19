"""Camera test: open the webcam and show the live feed.

Run from the project root:
    python vision/camera_test.py            # default camera (index 0)
    python vision/camera_test.py 1          # another camera, e.g. an external USB webcam

Press Q or Esc in the video window to quit.
"""

import sys

import cv2


def main() -> int:
    # Each camera connected to the computer has an index: 0 is usually the built-in one.
    camera_index = int(sys.argv[1]) if len(sys.argv) > 1 else 0

    # On Windows, the DirectShow backend (CAP_DSHOW) opens webcams faster and more
    # reliably than the default backend.
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(camera_index, backend)

    if not cap.isOpened():
        print(f"Could not open camera {camera_index}. Is it connected, or used by another app?")
        return 1

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera {camera_index} opened at {width}x{height}. Press Q or Esc to quit.")

    window = "ChessBot camera test"
    try:
        while True:
            # read() returns (success, frame); frame is a NumPy array of shape
            # (height, width, 3) in BGR colour order.
            ok, frame = cap.read()
            if not ok:
                print("Failed to read a frame from the camera.")
                return 1

            cv2.imshow(window, frame)

            # waitKey(1) waits 1 ms for a key and lets OpenCV redraw the window.
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):  # 27 = Esc
                break
            # Closing the window with the X button also quits.
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    sys.exit(main())
