"""Board calibration: click the 4 outer corners of the board on the live feed.

Run from the project root:
    python -m vision.calibrate          # camera 0
    python -m vision.calibrate 1        # another camera

Click the OUTER corner of each of these squares, in this order:
    a1  ->  h1  ->  h8  ->  a8
("Outer corner" = the corner of the playing area, not the edge of the wooden frame.)

Keys:   U = undo last click   R = start over   S or Enter = save (after 4 clicks)   Q / Esc = quit

The result is saved to calibration.json in the project root. Re-run this whenever
the camera or the board moves: the saved corners are only valid for this exact setup.
"""

import json
import sys
from pathlib import Path

import cv2

from vision.camera import frame_size, open_camera, read_frame

CALIBRATION_FILE = Path(__file__).resolve().parent.parent / "calibration.json"
CORNER_NAMES = ["a1", "h1", "h8", "a8"]
WINDOW = "ChessBot calibration"


def draw_text(img, text, org, scale=0.7, color=(255, 255, 255)):
    """Text with a black outline so it stays readable on any background."""
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def draw_overlay(frame, points):
    """Draw the clicked corners, the outline so far, and the next instruction."""
    for name, (x, y) in zip(CORNER_NAMES, points):
        cv2.circle(frame, (x, y), 6, (0, 0, 255), -1)
        draw_text(frame, name, (x + 10, y - 10), color=(0, 255, 255))
    for i in range(len(points) - 1):
        cv2.line(frame, points[i], points[i + 1], (0, 255, 0), 2)
    if len(points) == 4:
        cv2.line(frame, points[3], points[0], (0, 255, 0), 2)  # close the outline
        message = "Check the outline. S/Enter = save, U = undo, R = restart"
    else:
        message = f"Click the outer corner of {CORNER_NAMES[len(points)]}  ({len(points) + 1}/4)"
    draw_text(frame, message, (15, 35))


def save(points, camera_index, width, height):
    data = {
        "camera_index": camera_index,
        # The corners are pixel coordinates in a frame of this size.
        "frame_width": width,
        "frame_height": height,
        "corners": {name: [x, y] for name, (x, y) in zip(CORNER_NAMES, points)},
    }
    CALIBRATION_FILE.write_text(json.dumps(data, indent=2))
    print(f"Saved {CALIBRATION_FILE}")


def main() -> int:
    camera_index = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    try:
        cap = open_camera(camera_index, 1280, 720)
    except RuntimeError as err:
        print(err)
        return 1

    width, height = frame_size(cap)
    print(f"Camera {camera_index} delivering {width}x{height}.")
    if (width, height) != (1280, 720):
        print("Note: the camera does not support 1280x720; using the size above instead.")

    points: list[tuple[int, int]] = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))
            print(f"{CORNER_NAMES[len(points) - 1]}: ({x}, {y})")

    # WINDOW_AUTOSIZE shows the image at its real size, so click positions are
    # exactly the image's pixel coordinates.
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, on_mouse)

    try:
        while True:
            frame = read_frame(cap)
            draw_overlay(frame, points)
            cv2.imshow(WINDOW, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                print("Quit without saving.")
                return 0
            if key == ord("u") and points:
                points.pop()
            elif key == ord("r"):
                points.clear()
            elif key in (ord("s"), 13) and len(points) == 4:  # 13 = Enter
                save(points, camera_index, width, height)
                return 0
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                print("Window closed without saving.")
                return 0
    except RuntimeError as err:
        print(err)
        return 1
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(main())
