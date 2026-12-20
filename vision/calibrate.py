"""Board calibration screen: automatic detection, with manual clicking as a fallback.

Run from the project root:
    python -m vision.calibrate             # automatic first (camera 0)
    python -m vision.calibrate --manual    # go straight to manual clicking
    python -m vision.calibrate 1           # another camera
main.py shows the same screen when it starts and when you press C.

Automatic (see vision/auto_calibrate.py): finds the board's grid and guesses which
side is White from the darker pieces. The detected grid and corner names are drawn
on the live feed: check them, then accept.
    ENTER/S = accept   A = try again   M = manual   K = keep the saved calibration   Q = quit

Manual: click the OUTER corner of a1 -> h1 -> h8 -> a8 (the corner of the playing
area, not of the border).
    U = undo last click   R = start over   ENTER/S = save (after 4 clicks)   A = back to automatic

The result is saved to calibration.json in the project root.
"""

import sys

import cv2
import numpy as np

from vision.auto_calibrate import AutoCalibrationError, find_board
from vision.calibration_file import CORNER_NAMES, corners_for_frame, load_calibration, save_calibration
from vision.camera import average_frames, frame_size, open_camera, read_frame

WINDOW = "ChessBot calibration"
ENTER = 13


def draw_text(img, text, org, scale=0.7, color=(255, 255, 255)):
    """Text with a black outline so it stays readable on any background."""
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def draw_lines(img, lines, color=(255, 255, 255)):
    """Instruction lines at the top, on a darkened band so they read over the board."""
    band = img[0:15 + 30 * len(lines)]
    band[:] = (band * 0.45).astype(img.dtype)
    for i, line in enumerate(lines):
        draw_text(img, line, (15, 35 + 30 * i), color=color)


def draw_board_grid(img, corners):
    """Draw the 8x8 grid that the corners (a1, h1, h8, a8) define, and label the corners."""
    board = np.float32([[0, 8], [8, 8], [8, 0], [0, 0]])  # a1, h1, h8, a8 in squares
    to_camera = cv2.getPerspectiveTransform(board, corners.astype(np.float32))
    for i in range(9):
        for a, b in (((i, 0), (i, 8)), ((0, i), (8, i))):
            p = cv2.perspectiveTransform(np.float32([[a, b]]), to_camera)[0].astype(int)
            cv2.line(img, tuple(p[0]), tuple(p[1]), (0, 255, 0), 2 if i in (0, 8) else 1)
    center = corners.mean(axis=0)
    for name, corner in zip(CORNER_NAMES, corners):
        cv2.circle(img, tuple(corner.astype(int)), 7, (0, 0, 255), -1)
        # Put the label a little towards the board's centre, so it stays on screen.
        x, y = (corner + 0.08 * (center - corner)).astype(int)
        draw_text(img, name, (x - 18, y + 10), 0.9, (0, 255, 255))


def draw_clicks(img, points):
    """Manual mode: the clicked corners and the outline so far."""
    for name, (x, y) in zip(CORNER_NAMES, points):
        cv2.circle(img, (x, y), 6, (0, 0, 255), -1)
        draw_text(img, name, (x + 10, y - 10), color=(0, 255, 255))
    for i in range(len(points) - 1):
        cv2.line(img, points[i], points[i + 1], (0, 255, 0), 2)
    if len(points) == 4:
        cv2.line(img, points[3], points[0], (0, 255, 0), 2)  # close the outline


DEFAULT_INSTRUCTION = "Set up the pieces in the starting position."


def calibration_screen(cap, camera_index: int, saved: np.ndarray | None = None,
                       manual: bool = False,
                       instruction: str = DEFAULT_INSTRUCTION) -> np.ndarray | None:
    """Show the calibration screen until the user accepts a calibration or quits.

    saved: the current calibration (4x2, a1/h1/h8/a8, scaled to this camera's frame
    size), offered with K. instruction: what the pieces should look like, shown at the
    top (main.py takes its reference snapshot right after ENTER, so the board must
    already be set up). Returns the accepted corners (a new calibration is saved to
    calibration.json), or None if the user quit.
    """
    width, height = frame_size(cap)
    state = {"mode": "manual" if manual else "auto", "points": [], "auto": None, "error": None}

    def run_auto():
        state["auto"], state["error"] = None, None
        try:
            state["auto"] = find_board(average_frames(cap).astype(np.uint8))
        except AutoCalibrationError as err:
            state["error"] = str(err)

    def on_mouse(event, x, y, flags, param):
        if state["mode"] == "manual" and event == cv2.EVENT_LBUTTONDOWN and len(state["points"]) < 4:
            state["points"].append((x, y))

    # WINDOW_AUTOSIZE shows the image at its real size, so click positions are
    # exactly the image's pixel coordinates.
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, on_mouse)
    if state["mode"] == "auto":
        run_auto()

    keep = "   K = keep saved" if saved is not None else ""
    try:
        while True:
            frame = read_frame(cap)
            points, result = state["points"], state["auto"]

            if state["mode"] == "auto" and result is not None:
                draw_board_grid(frame, result.corners)
                draw_lines(frame, [instruction,
                                   f"Detected: White is at the {result.white_side} of the image.",
                                   f"ENTER = accept   A = retry   M = manual{keep}   Q = quit"])
                for i, warning in enumerate(result.warnings):
                    draw_text(frame, warning, (15, height - 20 - 30 * i), 0.6, (0, 165, 255))
            elif state["mode"] == "auto":
                draw_lines(frame, [instruction])
                draw_text(frame, "Automatic calibration failed:", (15, 65), color=(0, 165, 255))
                words, line, lines = state["error"].split(), "", []
                for word in words:  # wrap the explanation
                    if len(line) + len(word) > 75:
                        lines.append(line)
                        line = ""
                    line += word + " "
                lines.append(line)
                for i, text in enumerate(lines):
                    draw_text(frame, text, (15, 95 + 30 * i), 0.65)
                draw_text(frame, f"A = retry   M = manual{keep}   Q = quit", (15, 95 + 30 * len(lines)))
            else:
                draw_clicks(frame, points)
                if len(points) == 4:
                    message = "Check the outline. ENTER = save, U = undo, R = restart"
                else:
                    message = f"Click the outer corner of {CORNER_NAMES[len(points)]}  ({len(points) + 1}/4)"
                draw_lines(frame, [instruction, message, "A = automatic   Q = quit"])

            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):  # 27 = Esc
                return None
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return None
            if key == ord("k") and saved is not None:
                print("Keeping the saved calibration.")
                return saved
            if state["mode"] == "auto":
                if key in (ord("s"), ENTER) and result is not None:
                    save_calibration(result.corners, camera_index, width, height, "auto")
                    return result.corners
                if key == ord("a"):
                    run_auto()
                elif key == ord("m"):
                    state["mode"], state["points"] = "manual", []
            else:
                if key == ord("u") and points:
                    points.pop()
                elif key == ord("r"):
                    points.clear()
                elif key == ord("a"):
                    state["mode"] = "auto"
                    run_auto()
                elif key in (ord("s"), ENTER) and len(points) == 4:
                    corners = np.array(points, np.float32)
                    save_calibration(corners, camera_index, width, height, "manual")
                    return corners
    finally:
        cv2.destroyWindow(WINDOW)


def main() -> int:
    args = sys.argv[1:]
    manual = "--manual" in args
    numbers = [a for a in args if a.isdigit()]
    camera_index = int(numbers[0]) if numbers else 0

    saved_data = load_calibration()
    try:
        cap = open_camera(camera_index, 1280, 720)
    except RuntimeError as err:
        print(err)
        return 1

    width, height = frame_size(cap)
    print(f"Camera {camera_index} delivering {width}x{height}.")
    saved = None
    if saved_data is not None and saved_data["camera_index"] == camera_index:
        saved = corners_for_frame(saved_data, width, height)

    try:
        corners = calibration_screen(cap, camera_index, saved, manual)
    except RuntimeError as err:
        print(err)
        return 1
    finally:
        cap.release()
        cv2.destroyAllWindows()

    if corners is None:
        print("Quit without saving.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
