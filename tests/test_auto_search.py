"""Tests for vision/auto_search.py: keep trying on successive frames until stable."""

import unittest

import numpy as np

from tests import synthetic_camera as sc
from vision.auto_search import AutoSearch


def run(search, frames, attempts_per_frame=1):
    """Feed frames one by one, trying after each (as the calibration screen does)."""
    for frame in frames:
        search.feed(frame)
        for _ in range(attempts_per_frame):
            search.attempt()


class TestAutoSearch(unittest.TestCase):
    def setUp(self):
        self.frame, self.truth = sc.make_frame(0)

    def test_result_only_after_several_agreeing_detections(self):
        search = AutoSearch()
        run(search, [self.frame])
        self.assertIsNone(search.result)
        self.assertEqual(len(search.streak), 1)
        self.assertIsNotNone(search.candidate)         # shown as "confirming", not offered yet
        run(search, [self.frame, self.frame])
        self.assertIsNotNone(search.result)
        self.assertLess(float(np.hypot(*(search.result.corners - self.truth).T).max()), 3.0)
        self.assertEqual(search.result.white_side, "bottom")

    def test_recovers_after_failing_frames(self):
        # The camera is still adjusting (black frames), then the board is there.
        search = AutoSearch()
        black = np.zeros_like(self.frame)
        run(search, [black])
        self.assertIsNone(search.result)
        self.assertIn("grid", search.last_error)
        run(search, [self.frame] * 3)
        self.assertIsNotNone(search.result)
        self.assertIsNone(search.last_error)

    def test_a_board_that_moves_restarts_the_count(self):
        search = AutoSearch()
        shifted, _ = sc.make_frame(0, quad=sc.REAL_QUAD + np.float32([25, 0]))
        run(search, [self.frame, self.frame])
        self.assertEqual(len(search.streak), 2)
        run(search, [shifted])                         # moved by 25 px: not the same answer
        self.assertEqual(len(search.streak), 1)
        self.assertIsNone(search.result)
        run(search, [shifted, shifted])
        self.assertIsNotNone(search.result)

    def test_restart_forgets_everything(self):
        search = AutoSearch()
        run(search, [self.frame] * 3)
        self.assertIsNotNone(search.result)
        search.restart()
        self.assertEqual((search.result, search.streak, search.attempts), (None, [], 0))

    def test_every_other_attempt_uses_the_average_of_recent_frames(self):
        search = AutoSearch()
        for _ in range(3):
            search.feed(self.frame)
        search.attempts = 1
        self.assertEqual(search._image().dtype, np.uint8)
        self.assertEqual(search._image().shape, self.frame.shape)

    def test_no_averaging_while_the_scene_moves(self):
        # Averaging a moving scene gives a ghost image; the latest frame is used instead.
        search = AutoSearch()
        shifted, _ = sc.make_frame(0, quad=sc.REAL_QUAD + np.float32([25, 0]))
        for frame in (self.frame, self.frame, shifted):
            search.feed(frame)
        search.attempts = 1                       # an "averaging" turn
        self.assertIs(search._image(), shifted)
        still = AutoSearch()
        for _ in range(3):
            still.feed(self.frame)
        still.attempts = 1
        self.assertIsNot(still._image(), self.frame)   # averaged: a new array

    def test_no_frames_no_attempt(self):
        search = AutoSearch()
        search.attempt()
        self.assertEqual(search.attempts, 0)


if __name__ == "__main__":
    unittest.main()
