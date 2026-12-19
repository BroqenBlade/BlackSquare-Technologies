"""Top-down board view: warp the camera image so the board fills an 800x800 square.

Run from the project root (after vision.calibrate has created calibration.json):
    python -m vision.board_view

Two windows open:
  - "Camera"     : the raw feed with the calibrated board outline.
  - "Board view" : the warped top-down board, White's view (a1 bottom-left, h8 top-right),
                   with the 8x8 grid, square names, and a circle at each square's centre.
Press Q or Esc to quit.

How the warp works: see docs/perspective_warp.md.
"""

import json
import sys

import cv2
import numpy as np

from vision.calibrate import CALIBRATION_FILE, CORNER_NAMES
from vision.camera import frame_size, open_camera, read_frame

BOARD_PX = 800                 # side of the warped image, in pixels
SQUARE_PX = BOARD_PX // 8      # 100 px per square
SAMPLE_RADIUS = 20             # radius of the centre circle used later for occupancy

FILES = "abcdefgh"
RANKS = "12345678"

# Where each calibrated corner must land in the warped image.
# Image y grows downwards, so rank 1 (White's side) is at the bottom (y = BOARD_PX).
DESTINATION = {
    "a1": (0, BOARD_PX),
    "h1": (BOARD_PX, BOARD_PX),
    "h8": (BOARD_PX, 0),
    "a8": (0, 0),
}


def square_top_left(square: str) -> tuple[int, int]:
    """Pixel position of a square's top-left corner in the warped image, e.g. 'e4'."""
    file_index = FILES.index(square[0])   # a=0 ... h=7  -> column, left to right
    rank_index = RANKS.index(square[1])   # 1=0 ... 8=7  -> row, counted from the bottom
    return file_index * SQUARE_PX, (7 - rank_index) * SQUARE_PX


def square_center(square: str) -> tuple[int, int]:
    """Pixel position of a square's centre in the warped image."""
    x, y = square_top_left(square)
    return x + SQUARE_PX // 2, y + SQUARE_PX // 2


def load_calibration():
    """Load calibration.json. Returns (camera_index, (width, height), corners as 4x2 array)."""
    if not CALIBRATION_FILE.exists():
        raise RuntimeError(
            f"{CALIBRATION_FILE.name} not found. Run 'python -m vision.calibrate' first."
        )
    data = json.loads(CALIBRATION_FILE.read_text())
    corners = np.array([data["corners"][name] for name in CORNER_NAMES], dtype=np.float32)
    return data["camera_index"], (data["frame_width"], data["frame_height"]), corners


def compute_warp(corners: np.ndarray) -> np.ndarray:
    """3x3 perspective matrix mapping the 4 camera-image corners onto the 800x800 square."""
    destination = np.array([DESTINATION[name] for name in CORNER_NAMES], dtype=np.float32)
    return cv2.getPerspectiveTransform(corners, destination)


def open_board_camera():
    """Load the calibration, open its camera and build the warp.

    Returns (cap, matrix, corners). Raises RuntimeError if the calibration file is
    missing or the camera cannot be opened.
    """
    camera_index, (cal_w, cal_h), corners = load_calibration()
    cap = open_camera(camera_index, cal_w, cal_h)

    width, height = frame_size(cap)
    if (width, height) != (cal_w, cal_h):
        # Corners were clicked on a different image size: scale them to match.
        print(f"Warning: calibrated at {cal_w}x{cal_h} but camera gives {width}x{height}; "
              "scaling the corners. Re-run the calibration for best accuracy.")
        corners = corners * np.array([width / cal_w, height / cal_h], dtype=np.float32)

    # Computed once: valid as long as the camera and the board don't move.
    return cap, compute_warp(corners), corners


def warp_frame(frame: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Turn one camera frame into the 800x800 top-down board image."""
    return cv2.warpPerspective(frame, matrix, (BOARD_PX, BOARD_PX))


def draw_grid(board: np.ndarray) -> None:
    """Draw grid lines, square names and centre circles onto the warped image (in place)."""
    for i in range(9):
        p = min(i * SQUARE_PX, BOARD_PX - 1)  # keep the last line inside the image
        cv2.line(board, (p, 0), (p, BOARD_PX - 1), (0, 255, 0), 1)
        cv2.line(board, (0, p), (BOARD_PX - 1, p), (0, 255, 0), 1)

    for f in FILES:
        for r in RANKS:
            square = f + r
            x, y = square_top_left(square)
            cv2.putText(board, square, (x + 5, y + 18), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(board, square, (x + 5, y + 18), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 255, 255), 1, cv2.LINE_AA)
            cv2.circle(board, square_center(square), SAMPLE_RADIUS, (255, 0, 255), 2)


def main() -> int:
    try:
        cap, matrix, corners = open_board_camera()
    except RuntimeError as err:
        print(err)
        return 1

    outline = corners.astype(np.int32).reshape(-1, 1, 2)

    try:
        while True:
            frame = read_frame(cap)
            board = warp_frame(frame, matrix)
            draw_grid(board)

            cv2.polylines(frame, [outline], isClosed=True, color=(0, 255, 0), thickness=2)
            cv2.imshow("Camera", frame)
            cv2.imshow("Board view", board)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):  # 27 = Esc
                return 0
    except RuntimeError as err:
        print(err)
        return 1
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(main())
