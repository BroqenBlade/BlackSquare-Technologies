"""Keep trying to calibrate until the answer is stable (used by the calibration screen).

One attempt on one frame can fail for passing reasons: a hand over the board, a frame
taken while the camera is still adjusting its exposure or focus, a moment of blur.
Instead of giving up after the first failure, the screen feeds every camera frame to an
AutoSearch and calls attempt() repeatedly (on a background thread, so the live view
doesn't freeze). A result is only reported once the SAME board position and orientation
came out several times in a row: a single lucky or wrong detection is never offered.

No GUI in here: it only needs frames, so it is tested with synthetic ones.
"""

from collections import deque

import numpy as np

from vision.auto_calibrate import AutoCalibration, AutoCalibrationError, find_board

STABLE_COUNT = 3        # successive agreeing detections needed
AGREE_PX = 3.0          # "agreeing" = every corner within this many pixels
RECENT_FRAMES = 5       # frames kept; every other attempt uses their average (less noise)
STILL_LEVEL = 4.0       # ...but only if the oldest and newest differ by less than this (grey levels,
                        # mean absolute difference): averaging frames of a moving scene gives a ghost


class AutoSearch:
    def __init__(self, saved: np.ndarray | None = None, stable_count: int = STABLE_COUNT,
                 agree_px: float = AGREE_PX):
        self.saved = saved
        self.stable_count, self.agree_px = stable_count, agree_px
        self.frames: deque[np.ndarray] = deque(maxlen=RECENT_FRAMES)
        self.attempts = 0
        self.streak: list[AutoCalibration] = []    # successive agreeing detections so far
        self.last_error: str | None = None         # why the latest attempt failed, if it did
        self.result: AutoCalibration | None = None  # set once stable

    def feed(self, frame: np.ndarray) -> None:
        """Give it the latest camera frame (BGR uint8)."""
        self.frames.append(frame)

    def restart(self) -> None:
        """Forget everything and search again (the A key)."""
        self.streak, self.result, self.last_error, self.attempts = [], None, None, 0

    @property
    def candidate(self) -> AutoCalibration | None:
        """The latest successful detection, even if not yet confirmed."""
        return self.streak[-1] if self.streak else None

    def _image(self) -> np.ndarray | None:
        if not self.frames:
            return None
        latest = self.frames[-1]
        if self.attempts % 2 == 1 and len(self.frames) > 1:   # every other time: averaged
            motion = float(np.mean(np.abs(latest.astype(np.int16) - self.frames[0].astype(np.int16))))
            if motion < STILL_LEVEL:
                return np.mean(self.frames, axis=0).astype(np.uint8)
        return latest

    def attempt(self) -> None:
        """One detection attempt on the current frames. Updates the state; may take a
        fraction of a second to a few seconds, so call it off the display thread."""
        image = self._image()
        if image is None or self.result is not None:
            return
        self.attempts += 1
        try:
            found = find_board(image, self.saved)
        except AutoCalibrationError as err:
            self.streak, self.last_error = [], str(err)
            return
        self.last_error = None
        if self.streak and not self._agrees(self.streak[-1], found):
            self.streak = []   # it moved, or the answer changed: start counting again
        self.streak.append(found)
        if len(self.streak) >= self.stable_count:
            corners = np.median([c.corners for c in self.streak], axis=0).astype(np.float32)
            self.result = AutoCalibration(corners, found.white_side, found.warnings, found.detail)

    def _agrees(self, a: AutoCalibration, b: AutoCalibration) -> bool:
        return (a.white_side == b.white_side
                and float(np.hypot(*(a.corners - b.corners).T).max()) <= self.agree_px)
