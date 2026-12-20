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
