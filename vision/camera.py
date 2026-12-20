"""Shared webcam helpers for the vision scripts."""

import sys

import cv2

# Real webcams occasionally drop a frame. Only give up after this many failed reads in a row.
MAX_CONSECUTIVE_FAILURES = 10


def open_camera(index: int = 0, width: int = 1280, height: int = 720) -> cv2.VideoCapture:
    """Open a camera and ask for the given resolution.

    The camera may not support the requested resolution; it then picks the closest
    one it can do. Use frame_size() to see what it actually gave.
    Raises RuntimeError if the camera cannot be opened.
    """
    # DirectShow opens webcams faster and more reliably on Windows.
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open camera {index}. Is it connected, or used by another app?"
        )
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def frame_size(cap: cv2.VideoCapture) -> tuple[int, int]:
    """Return the (width, height) the camera is actually delivering."""
    return int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))


def warm_up(cap: cv2.VideoCapture, frames: int = 25) -> None:
    """Read and throw away the first frames after opening a camera.

    Webcams deliver dark, blurry or badly exposed frames for the first second or so while
    auto-exposure, white balance and focus settle. Calibrating on those is a common cause
    of "couldn't find the board" right at start-up.
    """
    for _ in range(frames):
        read_frame(cap)


def average_frames(cap: cv2.VideoCapture, n: int = 5):
    """Average n fresh frames to reduce camera noise. Returns a float32 BGR image."""
    read_frame(cap)  # discard one frame, in case the driver had an old one queued
    total = None
    for _ in range(n):
        frame = read_frame(cap).astype("float32")
        total = frame if total is None else total + frame
    return total / n


def read_frame(cap: cv2.VideoCapture):
    """Read one frame, retrying through occasional dropped frames.

    Returns a BGR image (NumPy array of shape (height, width, 3)).
    Raises RuntimeError if the camera keeps failing.
    """
    for _ in range(MAX_CONSECUTIVE_FAILURES):
        ok, frame = cap.read()
        if ok:
            return frame
    raise RuntimeError(
        f"The camera failed {MAX_CONSECUTIVE_FAILURES} reads in a row. "
        "Was it unplugged, or taken over by another app?"
    )
