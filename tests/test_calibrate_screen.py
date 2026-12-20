"""The calibration screen's text must never cover the camera view (vision/calibrate.py)."""

import unittest

import numpy as np

from vision.calibrate import GREEN, GREY, ORANGE, PANEL_H, WHITE, build_panel, compose_view, wrap_to_width


class TestCalibrationPanel(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.frame = rng.integers(0, 255, (720, 1280, 3)).astype(np.uint8)
        self.rows = [("Set up the pieces in the starting position.", WHITE, 0.6),
                     ("Detected: White is at the bottom of the image.", GREEN, 0.7),
                     ("a1 looks like a LIGHT square. " * 6, ORANGE, 0.55),
                     ("ENTER = accept   A = search again   M = manual", GREY, 0.55)]

    def test_camera_pixels_are_untouched(self):
        original = self.frame.copy()
        view = compose_view(self.frame, self.rows)
        np.testing.assert_array_equal(view[:720], original)   # not one pixel of text on it
        np.testing.assert_array_equal(self.frame, original)   # and the input isn't modified

    def test_panel_goes_below_the_image(self):
        view = compose_view(self.frame, self.rows)
        self.assertEqual(view.shape, (720 + PANEL_H, 1280, 3))
        self.assertGreater(len(np.unique(view[720:])), 1)     # the text is drawn there

    def test_clicks_on_the_camera_image_keep_their_coordinates(self):
        # The image is at the top, unshifted: pixel (x, y) of the camera is (x, y) in the window.
        view = compose_view(self.frame, self.rows)
        self.assertTrue((view[300, 500] == self.frame[300, 500]).all())

    def test_long_text_wraps_inside_the_width(self):
        import cv2
        lines = wrap_to_width("word " * 80, 0.6, 600)
        self.assertGreater(len(lines), 1)
        for line in lines:
            self.assertLessEqual(cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0][0], 600)

    def test_too_much_text_is_cut_not_overflowing(self):
        panel = build_panel(1280, [("a long warning " * 60, ORANGE, 0.55)] * 5)
        self.assertEqual(panel.shape, (PANEL_H, 1280, 3))


if __name__ == "__main__":
    unittest.main()
