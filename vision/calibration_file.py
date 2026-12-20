"""Reading and writing calibration.json (the 4 board corners in camera pixels)."""

import json
from pathlib import Path

import numpy as np

CALIBRATION_FILE = Path(__file__).resolve().parent.parent / "calibration.json"

# The outer corners of these squares, always stored in this order.
CORNER_NAMES = ["a1", "h1", "h8", "a8"]


def save_calibration(corners: np.ndarray, camera_index: int, width: int, height: int,
                     method: str) -> None:
    """Save 4 corners (in CORNER_NAMES order) clicked or found on a width x height frame."""
    data = {
        "camera_index": camera_index,
        "method": method,  # "auto" or "manual", for information only
        # The corners are pixel coordinates in a frame of this size.
        "frame_width": width,
        "frame_height": height,
        "corners": {name: [round(float(x), 1), round(float(y), 1)]
                    for name, (x, y) in zip(CORNER_NAMES, corners)},
    }
    CALIBRATION_FILE.write_text(json.dumps(data, indent=2))
    print(f"Saved {CALIBRATION_FILE.name} ({method}).")


def load_calibration() -> dict | None:
    """The saved calibration as a dict, or None if there is none yet."""
    if not CALIBRATION_FILE.exists():
        return None
    return json.loads(CALIBRATION_FILE.read_text())


def corners_for_frame(data: dict, width: int, height: int) -> np.ndarray:
    """The saved corners as a 4x2 float32 array, scaled to a width x height frame.

    Scaling is only an approximation (a different resolution can also crop the
    image differently), so main.py and board_view.py warn when it happens.
    """
    corners = np.array([data["corners"][name] for name in CORNER_NAMES], dtype=np.float32)
    scale = np.array([width / data["frame_width"], height / data["frame_height"]], np.float32)
    return corners * scale
