"""Board calibration screen: automatic detection, with manual clicking as a fallback.

Run from the project root:
    python -m vision.calibrate             # automatic first (camera 0)
    python -m vision.calibrate --manual    # go straight to manual clicking
    python -m vision.calibrate 1           # another camera
main.py shows the same screen when it starts and when you press C.

Automatic (see vision/auto_calibrate.py, vision/auto_search.py): keeps searching on the
live camera until it finds the board's grid the same way several times in a row (so a
hand passing over the board or a frame taken while the camera adjusts just delays it),
and guesses which side is White from the darker pieces. The detected grid and corner
names are drawn on the live feed: check them, then accept.
    ENTER/S = accept   A = search again   M = manual   K = keep the saved calibration
    D = save this frame to calibration_failures/ (to look at why it fails)   Q = quit

Manual: click the OUTER corner of a1 -> h1 -> h8 -> a8 (the corner of the playing
area, not of the border).
    U = undo last click   R = start over   ENTER/S = save (after 4 clicks)   A = back to automatic

The result is saved to calibration.json in the project root.
"""

import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from vision.auto_search import STABLE_COUNT, AutoSearch
from vision.calibration_file import CORNER_NAMES, corners_for_frame, load_calibration, save_calibration
from vision.camera import frame_size, open_camera, read_frame, warm_up

WINDOW = "ChessBot calibration"
ENTER = 13
FAILURE_DIR = Path(__file__).resolve().parent.parent / "calibration_failures"


def draw_text(img, text, org, scale=0.7, color=(255, 255, 255)):
    """Text with a black outline so it stays readable on any background."""
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


# All the text lives in its own panel BELOW the camera image, never on top of it: the
# camera view stays completely clear (only the board grid and corner names are drawn on it).
PANEL_H = 160
PANEL_BG = (40, 40, 40)
WHITE, GREY, GREEN, ORANGE, CYAN = (235, 235, 235), (150, 150, 150), (110, 220, 110), (0, 165, 255), (0, 255, 255)


def build_panel(width: int, rows: list[tuple[str, tuple, float]]) -> np.ndarray:
    """The text panel: rows of (text, colour, size), wrapped to the width. Text that
    doesn't fit in PANEL_H is cut off (the most important rows come first)."""
    panel = np.full((PANEL_H, width, 3), PANEL_BG, np.uint8)
    y = 10
    for text, color, scale in rows:
        line_h = int(38 * scale)
        for line in wrap_to_width(text, scale, width - 30):
            y += line_h
            if y > PANEL_H - 6:
                return panel
            cv2.putText(panel, line, (15, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
    return panel


def wrap_to_width(text: str, scale: float, max_px: int) -> list[str]:
    """Break text into lines that are at most max_px wide when drawn at this size."""
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if line and cv2.getTextSize(trial, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] > max_px:
            lines.append(line)
            line = word
        else:
            line = trial
    return lines + [line]


def compose_view(frame: np.ndarray, rows: list[tuple[str, tuple, float]]) -> np.ndarray:
    """The camera frame, untouched, with the text panel under it."""
    return np.vstack([frame, build_panel(frame.shape[1], rows)])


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


def save_debug_frame(frame: np.ndarray, note: str) -> Path:
    """Write the frame (and what the program said about it) to calibration_failures/."""
    FAILURE_DIR.mkdir(exist_ok=True)
    stem = FAILURE_DIR / datetime.now().strftime("frame_%Y%m%d_%H%M%S")
    cv2.imwrite(str(stem.with_suffix(".png")), frame)
    stem.with_suffix(".txt").write_text(note + "\n", encoding="utf-8")
    return stem.with_suffix(".png")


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
    state = {"mode": "manual" if manual else "auto", "points": []}
    search = AutoSearch(saved)
    executor = ThreadPoolExecutor(max_workers=1)   # detection runs here, the live view keeps going
    job = None
    note = {"text": ""}                            # message about a saved debug frame

    def on_mouse(event, x, y, flags, param):
        if (state["mode"] == "manual" and event == cv2.EVENT_LBUTTONDOWN
                and len(state["points"]) < 4 and y < height):   # (not in the text panel below)
            state["points"].append((x, y))

    # WINDOW_AUTOSIZE shows the image at its real size, so click positions are
    # exactly the image's pixel coordinates.
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, on_mouse)
    warm_up(cap)   # the first frames are dark / blurry while the camera adjusts

    keep = "   K = keep saved" if saved is not None else ""
    try:
        while True:
            frame = read_frame(cap)
            points, result = state["points"], search.result

            if state["mode"] == "auto" and result is None:
                search.feed(frame.copy())
                if job is not None and job.done():
                    job.result()          # (re-raises a crash in the detector, if any)
                    job = None
                if job is None:
                    job = executor.submit(search.attempt)

            if state["mode"] == "auto" and result is not None:
                draw_board_grid(frame, result.corners)
                rows = [(instruction, WHITE, 0.6),
                        (f"Detected: White is at the {result.white_side} of the image.", GREEN, 0.7)]
                rows += [(warning, ORANGE, 0.55) for warning in result.warnings]
                rows.append((f"ENTER = accept   A = search again   M = manual{keep}   "
                             "D = save frame   Q = quit", GREY, 0.55))
            elif state["mode"] == "auto":
                candidate = search.candidate
                rows = [(instruction, WHITE, 0.6)]
                if candidate is not None:   # found, being confirmed on the next frames
                    draw_board_grid(frame, candidate.corners)
                    rows.append((f"Board found, confirming ({len(search.streak)}/{STABLE_COUNT})...",
                                 GREEN, 0.7))
                else:
                    rows.append((f"Searching for the board... (try {search.attempts})", CYAN, 0.7))
                    if search.last_error:
                        rows.append((search.last_error, ORANGE, 0.55))
                    rows.append(("Keep the whole board in view; no hands, glare or shadows on it.",
                                 GREY, 0.55))
                rows.append((f"M = manual{keep}   D = save frame   Q = quit", GREY, 0.55))
            else:
                draw_clicks(frame, points)
                if len(points) == 4:
                    message = "Check the outline. ENTER = save, U = undo, R = restart"
                else:
                    message = f"Click the outer corner of {CORNER_NAMES[len(points)]}  ({len(points) + 1}/4)"
                rows = [(instruction, WHITE, 0.6), (message, GREEN, 0.7),
                        ("A = automatic   Q = quit", GREY, 0.55)]
            if note["text"]:
                rows.insert(2, (note["text"], GREEN, 0.5))

            cv2.imshow(WINDOW, compose_view(frame, rows))
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):  # 27 = Esc
                return None
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return None
            if key == ord("k") and saved is not None:
                print("Keeping the saved calibration.")
                return saved
            if key == ord("d"):
                why = (f"detected: {result.detail}" if result is not None
                       else f"searching, try {search.attempts}: {search.last_error}")
                path = save_debug_frame(frame, why)
                note["text"] = f"Saved {path.name} in calibration_failures/"
                print(note["text"])
            if state["mode"] == "auto":
                if key in (ord("s"), ENTER) and result is not None:
                    print(f"Calibration: {result.detail}")
                    save_calibration(result.corners, camera_index, width, height, "auto")
                    return result.corners
                if key == ord("a"):
                    search.restart()
                elif key == ord("m"):
                    state["mode"], state["points"] = "manual", []
            else:
                if key == ord("u") and points:
                    points.pop()
                elif key == ord("r"):
                    points.clear()
                elif key == ord("a"):
                    state["mode"] = "auto"
                    search.restart()
                elif key in (ord("s"), ENTER) and len(points) == 4:
                    corners = np.array(points, np.float32)
                    save_calibration(corners, camera_index, width, height, "manual")
                    return corners
    finally:
        executor.shutdown(wait=False, cancel_futures=True)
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
