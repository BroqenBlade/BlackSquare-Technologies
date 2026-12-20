"""Automatic board calibration: find the board and guess which side is White.

How it works (details in docs/auto_calibration.md):
  1. Find the 7x7 grid of INNER corners (the points where 4 squares meet) with
     OpenCV's chessboard detector. These are high-contrast X-shaped points, mostly
     visible between the pieces, unlike the board's outer edge, which often blends
     into the border or the table.
  2. Fit a perspective transform (homography) from ideal grid positions to those 49
     points, and use it to extend the grid by one square on each side: that gives
     the 4 outer corners of the playing area.
  3. Look at the top-down view to decide the orientation:
       - the two opposite sides with pieces next to them are rank 1/2 and rank 7/8;
       - the side whose pieces are darker is Black, the other one White;
       - seen from White's side, a1 is the corner on White's left.
  4. Sanity check: a1 must be a dark square ("light on the right").

find_board() works on a single image, so it can be tested without a camera.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

# Side of the image where White sits -> rotation index used to name the corners.
WHITE_SIDES = ["bottom", "left", "top", "right"]

_WARP_PX = 800
_SQ = _WARP_PX // 8
_SAMPLE_RADIUS = 30   # centre region used to look at a square's contents

# Thresholds for the checks (see docs/auto_calibration.md).
MIN_PIECE_CONTRAST = 1.4   # piece texture at the occupied sides vs. the middle of the board
MIN_SIDE_BRIGHTNESS_DIFF = 10.0  # grey levels between White's and Black's pieces
MIN_CHECKER_CONTRAST = 15.0      # grey levels between light and dark empty squares


class AutoCalibrationError(Exception):
    """The board could not be found or its orientation could not be decided."""


@dataclass
class AutoCalibration:
    corners: np.ndarray            # 4x2 float32, camera pixels, order a1, h1, h8, a8
    white_side: str                # "bottom", "left", "top" or "right" of the camera image
    warnings: list[str] = field(default_factory=list)


# ------------------------------------------------------------------- 1-2: find the board

def find_inner_corners(gray: np.ndarray) -> np.ndarray:
    """The 49 inner corners as a (7, 7, 2) array, in the detector's own grid order."""
    # LARGER lets the detector return a bigger grid than the minimum 3x3 asked for;
    # EXHAUSTIVE makes it try harder. We then insist on the full 7x7 grid: with fewer
    # rows, we couldn't tell where the board ends.
    flags = cv2.CALIB_CB_LARGER | cv2.CALIB_CB_EXHAUSTIVE
    found, corners, meta = cv2.findChessboardCornersSBWithMeta(gray, (3, 3), flags)
    if not found or meta.shape != (7, 7):
        size = "none" if not found else f"{meta.shape[1]}x{meta.shape[0]}"
        raise AutoCalibrationError(
            f"Couldn't find the 7x7 inner corners of the board (found: {size}). "
            "Make sure the whole board is in view, evenly lit, and not covered by hands.")
    return corners.reshape(7, 7, 2)


def outer_corners_from_inner(inner: np.ndarray) -> np.ndarray:
    """Extend the inner-corner grid by one square on each side: the 4 board corners.

    Inner corner (row r, column c) is at grid position (c + 1, r + 1), measured in
    squares from one board corner. A homography fitted to all 49 points averages out
    small detection errors, then maps the board corners (0,0), (8,0), (8,8), (0,8).
    """
    grid = np.array([[c + 1, r + 1] for r in range(7) for c in range(7)], np.float32)
    homography, _ = cv2.findHomography(grid, inner.reshape(-1, 2).astype(np.float32))
    board = np.array([[[0, 0]], [[8, 0]], [[8, 8]], [[0, 8]]], np.float32)
    return cv2.perspectiveTransform(board, homography).reshape(4, 2)


def order_clockwise(points: np.ndarray) -> np.ndarray:
    """Sort 4 points as they appear on screen: top-left, top-right, bottom-right, bottom-left."""
    center = points.mean(axis=0)
    # With image y pointing down, increasing angle goes clockwise on screen.
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    ordered = points[np.argsort(angles)]
    start = np.argmin(ordered.sum(axis=1))  # top-left has the smallest x + y
    return np.roll(ordered, -start, axis=0)


# ------------------------------------------------------------------ 3-4: orientation

def warp_to_square(image: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Warp so that quad[0..3] land on the top-left, top-right, bottom-right, bottom-left."""
    target = np.array([[0, 0], [_WARP_PX, 0], [_WARP_PX, _WARP_PX], [0, _WARP_PX]], np.float32)
    matrix = cv2.getPerspectiveTransform(quad.astype(np.float32), target)
    return cv2.warpPerspective(image, matrix, (_WARP_PX, _WARP_PX))


def square_stats(gray_top_down: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-square (8x8) brightness and texture in the centre of each square.

    Row 0 is the top of the warped image. Texture = standard deviation of the grey
    levels: an empty square is nearly uniform (low), a piece adds edges and shading (high).
    """
    yy, xx = np.mgrid[0:_SQ, 0:_SQ]
    circle = (xx - _SQ / 2) ** 2 + (yy - _SQ / 2) ** 2 <= _SAMPLE_RADIUS ** 2
    brightness = np.zeros((8, 8))
    texture = np.zeros((8, 8))
    for row in range(8):
        for col in range(8):
            pixels = gray_top_down[row * _SQ:(row + 1) * _SQ, col * _SQ:(col + 1) * _SQ][circle]
            brightness[row, col] = pixels.mean()
            texture[row, col] = pixels.std()
    return brightness, texture


def white_side_from_stats(brightness: np.ndarray, texture: np.ndarray) -> tuple[int, list[str]]:
    """Decide where White sits in the warped image. Returns (index in WHITE_SIDES, warnings).

    Pieces stand on the 2 outer rows of two opposite sides. Compare the piece texture
    of those outer rows with the 4 middle ones, once across rows and once across
    columns: the direction with the strongest contrast is the rank direction.
    Then the side with the brighter pieces is White.
    """
    def side_contrast(tex):  # tex rows = candidate ranks
        ends = np.concatenate([tex[:2], tex[6:]]).mean()
        middle = tex[2:6].mean()
        return ends / max(middle, 1e-6)

    row_contrast = side_contrast(texture)       # pieces at the top and bottom?
    col_contrast = side_contrast(texture.T)     # pieces at the left and right?
    if max(row_contrast, col_contrast) < MIN_PIECE_CONTRAST:
        raise AutoCalibrationError(
            "Found the board, but couldn't tell which sides the pieces are on. "
            "Set up the pieces on their starting ranks, or calibrate manually.")

    warnings = []
    if row_contrast >= col_contrast:
        first, last = brightness[:2].mean(), brightness[6:].mean()   # top, bottom
        sides = ("top", "bottom")
    else:
        first, last = brightness[:, :2].mean(), brightness[:, 6:].mean()  # left, right
        sides = ("left", "right")
    if abs(first - last) < MIN_SIDE_BRIGHTNESS_DIFF:
        warnings.append("Unsure which side is White: both sides' pieces look equally "
                        "bright. Check the a1 label before accepting.")
    white = sides[0] if first > last else sides[1]
    return WHITE_SIDES.index(white), warnings


def name_corners(clockwise: np.ndarray, white_index: int) -> np.ndarray:
    """Pick a1, h1, h8, a8 from the on-screen corners [TL, TR, BR, BL].

    Seen from White's side, a1 is the near-left corner, h1 near-right, h8 far-right,
    a8 far-left. With White at the bottom: a1 = BL, h1 = BR, h8 = TR, a8 = TL.
    Each quarter turn of White's position around the board shifts this by one corner.
    """
    k = white_index
    return np.array([clockwise[(3 + k) % 4], clockwise[(2 + k) % 4],
                     clockwise[(1 + k) % 4], clockwise[k % 4]], np.float32)


def checker_contrast(brightness_white_view: np.ndarray, texture: np.ndarray) -> float:
    """Light minus dark squares, over the middle ranks, in White's view (a1 bottom-left).

    Positive and large when a1 is a dark square, as it should be. Squares with a lot
    of texture (pieces) are left out so they don't blur the comparison.
    """
    light, dark = [], []
    limit = np.median(texture[2:6])
    for row in range(2, 6):
        for col in range(8):
            if texture[row, col] > 2 * limit + 5:
                continue  # probably a piece
            rank_index = 7 - row  # row 0 is rank 8 in White's view
            (light if (col + rank_index) % 2 == 1 else dark).append(brightness_white_view[row, col])
    if not light or not dark:
        return 0.0
    return float(np.mean(light) - np.mean(dark))


# ------------------------------------------------------------------------- main entry

def find_board(image: np.ndarray) -> AutoCalibration:
    """Find the board corners and orientation in a camera image (BGR or grey).

    Raises AutoCalibrationError with an explanation if it can't.
    """
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = gray.astype(np.uint8)

    inner = find_inner_corners(gray)
    clockwise = order_clockwise(outer_corners_from_inner(inner))

    brightness, texture = square_stats(warp_to_square(gray, clockwise))
    white_index, warnings = white_side_from_stats(brightness, texture)
    corners = name_corners(clockwise, white_index)

    # Re-warp in White's view (a1 bottom-left) to check the square colours.
    white_view = warp_to_square(gray, np.array([corners[3], corners[2], corners[1], corners[0]]))
    brightness_wv, texture_wv = square_stats(white_view)
    contrast = checker_contrast(brightness_wv, texture_wv)
    if abs(contrast) < MIN_CHECKER_CONTRAST:
        warnings.append("The squares inside the detected grid don't alternate clearly; "
                        "the grid may be misplaced.")
    elif contrast < 0:
        warnings.append("a1 looks like a LIGHT square. The board may be turned 90 degrees "
                        "(a1 should be dark, 'light on the right'), or the camera image mirrored.")

    return AutoCalibration(corners, WHITE_SIDES[white_index], warnings)
