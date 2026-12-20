"""Tests for vision/auto_calibrate.py, on synthetic camera images.

A top-down board (green/white squares, white border, discs as pieces) is rendered,
rotated so White sits on each side in turn, then warped into a 1280x720 "camera"
image with some perspective. The detected corners must match the known ones.
"""

import unittest

import cv2
import numpy as np

from vision.auto_calibrate import AutoCalibrationError, find_board, order_clockwise

CANVAS = 1000            # top-down canvas: 100 px border + 8 x 100 px squares
LIGHT, DARK = (235, 235, 235), (80, 110, 20)   # BGR: white and green squares
WHITE_PIECE, BLACK_PIECE = (200, 225, 235), (30, 30, 30)

# Board corners in the canvas, White's view (a1 bottom-left): a1, h1, h8, a8.
BOARD_CORNERS = np.float32([[100, 900], [900, 900], [900, 100], [100, 100]])


def render_top_down() -> np.ndarray:
    img = np.full((CANVAS, CANVAS, 3), 245, np.uint8)  # white border
    for file_index in range(8):
        for rank_index in range(8):
            x, y = 100 + 100 * file_index, 100 + 100 * (7 - rank_index)
            light = (file_index + rank_index) % 2 == 1
            img[y:y + 100, x:x + 100] = LIGHT if light else DARK
            if rank_index in (0, 1, 6, 7):
                color = WHITE_PIECE if rank_index < 2 else BLACK_PIECE
                cv2.circle(img, (x + 50, y + 50), 30, (90, 90, 90), -1)  # outline / shadow
                cv2.circle(img, (x + 50, y + 50), 26, color, -1)
    return img


def rotate_points(points: np.ndarray, k: int) -> np.ndarray:
    """Where points move under np.rot90(image, k) (quarter turns counterclockwise)."""
    for _ in range(k):
        points = np.stack([points[:, 1], CANVAS - points[:, 0]], axis=1)
    return points


def camera_image(k: int) -> tuple[np.ndarray, np.ndarray]:
    """A synthetic camera frame and the true a1, h1, h8, a8 corners in it."""
    top_down = np.ascontiguousarray(np.rot90(render_top_down(), k))
    canvas_quad = np.float32([[0, 0], [CANVAS, 0], [CANVAS, CANVAS], [0, CANVAS]])
    camera_quad = np.float32([[300, 15], [1000, 30], [1040, 705], [260, 690]])  # mild perspective
    matrix = cv2.getPerspectiveTransform(canvas_quad, camera_quad)
    frame = cv2.warpPerspective(top_down, matrix, (1280, 720), borderValue=(200, 200, 200))
    truth = cv2.perspectiveTransform(rotate_points(BOARD_CORNERS, k).reshape(-1, 1, 2), matrix)
    return frame, truth.reshape(4, 2)


class TestFindBoard(unittest.TestCase):
    def test_all_four_orientations(self):
        for k, expected_side in [(0, "bottom"), (1, "right"), (2, "top"), (3, "left")]:
            with self.subTest(white_side=expected_side):
                frame, truth = camera_image(k)
                result = find_board(frame)
                self.assertEqual(result.white_side, expected_side)
                error = np.hypot(*(result.corners - truth).T).max()
                self.assertLess(error, 3.0, f"corner error {error:.1f} px")
                self.assertEqual(result.warnings, [])

    def test_no_board_raises(self):
        blank = np.full((720, 1280, 3), 128, np.uint8)
        with self.assertRaises(AutoCalibrationError):
            find_board(blank)

    def test_board_without_pieces_raises_orientation_error(self):
        # The grid is found, but nothing tells which side is White.
        img = render_top_down()
        img[:] = 245
        for f in range(8):
            for r in range(8):
                x, y = 100 + 100 * f, 100 + 100 * (7 - r)
                img[y:y + 100, x:x + 100] = LIGHT if (f + r) % 2 == 1 else DARK
        frame = cv2.resize(img, (720, 720))
        with self.assertRaises(AutoCalibrationError) as ctx:
            find_board(frame)
        self.assertIn("which sides the pieces are on", str(ctx.exception))


class TestOrderClockwise(unittest.TestCase):
    def test_orders_from_top_left(self):
        points = np.float32([[10, 90], [90, 10], [10, 10], [90, 90]])
        np.testing.assert_array_equal(
            order_clockwise(points), np.float32([[10, 10], [90, 10], [90, 90], [10, 90]]))


if __name__ == "__main__":
    unittest.main()


# --------------------------------------------------------------------------------------
# Robustness: the framing of the real set-up (board filling the frame, white border) and
# the things that make real frames harder than the clean synthetic ones above.

import cv2  # noqa: E402  (grouped with the new tests)

from tests import synthetic_camera as sc  # noqa: E402
from vision.auto_calibrate import (  # noqa: E402
    GRID,
    checker_alternation,
    correct_shift,
    find_inner_corners,
    lattice_points,
    orientation_from_saved,
)

WHITE_SIDE_FOR_K = ["bottom", "right", "top", "left"]


def corner_error(result, truth) -> float:
    return float(np.hypot(*(result.corners - truth).T).max())


class TestRealFraming(unittest.TestCase):
    """The board nearly fills the 1280x720 frame, with a white border like the real board."""

    def test_all_four_orientations(self):
        # Regression: with OpenCV's "largest grid" mode this found 7x7 only half the time
        # (it answered 4x3, 8x7, 7x8 ...), and differently when the board was turned 90 degrees.
        for k in range(4):
            with self.subTest(k=k):
                frame, truth = sc.make_frame(k)
                result = find_board(frame)
                self.assertEqual(result.white_side, WHITE_SIDE_FOR_K[k])
                self.assertLess(corner_error(result, truth), 3.0)
                self.assertEqual(result.warnings, [])
                self.assertIn("full 7x7 grid", result.detail)

    def test_exact_grid_not_oversized_one(self):
        gray = cv2.cvtColor(sc.make_frame(1)[0], cv2.COLOR_BGR2GRAY)
        corners, how = find_inner_corners(gray)
        self.assertEqual(corners.shape, (7, 7, 2))
        self.assertEqual(how, "plain")


class TestDegradedFrames(unittest.TestCase):
    rng = np.random.default_rng(5)

    def check(self, degrade, leans=(0.0, 1.0), ks=range(4), tolerance=4.0):
        for lean in leans:
            for k in ks:
                with self.subTest(lean=lean, k=k):
                    frame, truth = sc.make_frame(k, lean)
                    result = find_board(degrade(frame))
                    self.assertEqual(result.white_side, WHITE_SIDE_FOR_K[k], result.detail)
                    self.assertLess(corner_error(result, truth), tolerance, result.detail)

    def test_noise(self):
        self.check(lambda f: sc.add_noise(f, 15, self.rng))

    def test_blur(self):
        self.check(lambda f: sc.blur(f, 3.0))

    def test_light_falling_off_to_one_side(self):
        self.check(lambda f: sc.gradient(f, 0.5))

    def test_jpeg_compression(self):
        self.check(lambda f: sc.jpeg(f, 25))

    def test_low_contrast(self):
        self.check(lambda f: sc.low_contrast(f, 0.35))

    def test_dark_image_as_in_the_first_frames_of_a_webcam(self):
        self.check(lambda f: sc.add_noise(sc.darken(f, 0.12), 4, self.rng), leans=(0.0,))

    def test_hand_over_one_corner_uses_a_partial_grid(self):
        # Corners at the bottom right are hidden: the full 7x7 can't be found.
        frame, truth = sc.make_frame(0)
        result = find_board(sc.hand(frame, (700, 400, 960, 700)))
        self.assertIn("partial grid", result.detail)
        self.assertLess(corner_error(result, truth), 4.0)
        self.assertEqual(result.white_side, "bottom")

    def test_leaning_pieces_and_blur_dont_shift_the_grid_by_a_square(self):
        # Regression: this frame gave a grid one square off (72 px error, "a1 looks light").
        frame, truth = sc.make_frame(2, 1.0)
        result = find_board(sc.blur(frame, 1.5))
        self.assertLess(corner_error(result, truth), 3.0, result.detail)


class TestNeverAWrongAnswer(unittest.TestCase):
    """When the board can't be seen, say so: a wrong calibration ruins every square."""

    def assertRefuses(self, frame):
        with self.assertRaises(AutoCalibrationError):
            find_board(frame)

    def test_hand_over_the_middle(self):
        self.assertRefuses(sc.hand(sc.make_frame(0)[0], (450, 250, 700, 450)))

    def test_blank_and_noise_frames(self):
        self.assertRefuses(np.full((720, 1280, 3), 128, np.uint8))
        self.assertRefuses(np.random.default_rng(0).integers(0, 255, (720, 1280, 3)).astype(np.uint8))

    def test_black_frame(self):
        self.assertRefuses(np.zeros((720, 1280, 3), np.uint8))

    def test_very_dark_frame_is_still_read(self):
        # A webcam's first frames: a few grey levels of signal. Stretching rescues them.
        frame, truth = sc.make_frame(0)
        self.assertLess(corner_error(find_board(sc.darken(frame, 0.02)), truth), 4.0)


class TestShiftCorrection(unittest.TestCase):
    def setUp(self):
        top_down = sc.render_top_down(0.0)
        self.frame, matrix = sc.to_camera(top_down)
        self.gray = cv2.cvtColor(self.frame, cv2.COLOR_BGR2GRAY)
        # lattice (squares from the board corner) -> canvas pixels -> camera pixels
        self.true_h = matrix @ np.array([[100, 0, 100], [0, 100, 100], [0, 0, 1]], np.float64)

    def shifted(self, dx, dy):
        return self.true_h @ np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], np.float64)

    def test_true_placement_alternates_best(self):
        true_score = checker_alternation(self.gray, self.true_h)
        self.assertGreater(true_score, 0.95)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            self.assertLess(checker_alternation(self.gray, self.shifted(dx, dy)), true_score - 0.08)

    def test_a_hypothesis_one_square_off_is_slid_back(self):
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            with self.subTest(shift=(dx, dy)):
                corrected, score, shift = correct_shift(self.gray, self.shifted(dx, dy))
                self.assertEqual(shift, (-dx, -dy))
                np.testing.assert_allclose(corrected / corrected[2, 2], self.true_h / self.true_h[2, 2],
                                           rtol=1e-6, atol=1e-6)

    def test_a_correct_hypothesis_is_left_alone(self):
        _, _, shift = correct_shift(self.gray, self.true_h)
        self.assertEqual(shift, (0, 0))


class TestOrientationFromSavedCalibration(unittest.TestCase):
    def test_board_without_pieces_takes_the_saved_orientation(self):
        frame, truth = sc.make_frame(1, pieces=False)   # White on the right; no pieces to show it
        with self.assertRaises(AutoCalibrationError):
            find_board(frame)
        saved = truth + np.float32([[3, -2], [-2, 4], [2, 2], [-3, 1]])   # camera moved a little
        result = find_board(frame, saved)
        self.assertEqual(result.white_side, "right")
        self.assertLess(corner_error(result, truth), 3.0)
        self.assertTrue(any("previous calibration" in w for w in result.warnings))

    def test_saved_calibration_far_away_is_not_trusted(self):
        frame, truth = sc.make_frame(1, pieces=False)
        elsewhere = truth + 300
        with self.assertRaises(AutoCalibrationError):
            find_board(frame, elsewhere)

    def test_orientation_from_saved_picks_the_nearest_naming(self):
        clockwise = order_clockwise(sc.make_frame(0)[1])
        from vision.auto_calibrate import name_corners
        for k in range(4):
            self.assertEqual(orientation_from_saved(clockwise, name_corners(clockwise, k) + 2.0), k)
