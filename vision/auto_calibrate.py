"""Automatic board calibration: find the board and guess which side is White.

How it works (details in docs/auto_calibration.md):
  1. Find the grid of INNER corners (the points where 4 squares meet) with OpenCV's
     chessboard detector, asking for exactly the 7x7 grid. These are high-contrast
     X-shaped points, mostly visible between the pieces, unlike the board's outer edge,
     which often blends into the border or the table. The detector is tried on several
     versions of the image (plain, contrast-stretched, half size, CLAHE) because each
     one copes with different problems (dark or flat images, noise, blur).
     If the full grid can't be found (pieces or a hand hide some corners), a PARTIAL
     grid is accepted: its place inside the 8x8 board is found by checking which
     placement makes the 64 squares alternate light and dark.
  2. Fit a perspective transform (homography) from ideal grid positions to the corners,
     check every predicted corner against the image (an X junction must be there) and
     refit on the ones that are. It then extends the grid by one square on each side:
     the 4 outer corners of the playing area.
  3. Look at the top-down view to decide the orientation:
       - the two opposite sides with pieces next to them are rank 1/2 and rank 7/8;
       - the side whose pieces are darker is Black, the other one White;
       - seen from White's side, a1 is the corner on White's left.
     With no pieces to look at (mid-game), the saved calibration can decide instead.
  4. Sanity checks: the shape of the board, and a1 must be a dark square.

Why not OpenCV's "largest grid" mode (CALIB_CB_LARGER): on a board whose white squares
touch a white border it returns grids of the wrong size (4x3, 8x7...) and the same board
turned by 90 degrees gave a different answer. Asking for exactly 7x7 is far more reliable.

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

# Grid detection.
GRID = 7                         # inner corners per side of an 8x8 board
MIN_PARTIAL_CORNERS = 12         # a partial grid needs at least this many corners
PARTIAL_SIZES = [(7, 6), (6, 7), (6, 6), (7, 5), (5, 7), (6, 5), (5, 6), (5, 5),
                 (7, 4), (4, 7), (6, 4), (4, 6), (5, 4), (4, 5), (4, 4), (7, 3), (3, 7)]
MIN_PLACEMENT_SCORE = 0.55       # how well a partial grid's placement makes squares alternate
MIN_PLACEMENT_MARGIN = 0.08      # ...and how far ahead of the next placement it must be
MIN_VERIFIED_CORNERS = 12        # corners confirmed as X junctions after the first fit
MIN_INLIER_FRACTION = 0.6        # of those, the share that must agree with the final fit
MIN_INLIERS = 16                 # ...and at least this many (hidden corners are normal)
MIN_BOARD_AREA = 0.04            # board area / image area
MAX_SIDE_RATIO = 2.0             # longest / shortest board side, in the image
SNAP_TOLERANCE = 1.0             # saved calibration matches if corners are within this many squares


class AutoCalibrationError(Exception):
    """The board could not be found or its orientation could not be decided."""


@dataclass
class AutoCalibration:
    corners: np.ndarray            # 4x2 float32, camera pixels, order a1, h1, h8, a8
    white_side: str                # "bottom", "left", "top" or "right" of the camera image
    warnings: list[str] = field(default_factory=list)
    detail: str = ""               # how the board was found, for the log


# ------------------------------------------------------------------- 1-2: find the board

def _stretch(gray: np.ndarray) -> np.ndarray:
    """Stretch the brightest 98% of the grey levels over 0-255: rescues dark or flat images."""
    low, high = np.percentile(gray, (1, 99))
    stretched = (gray.astype(np.float32) - low) * (255.0 / max(high - low, 1.0))
    return np.clip(stretched, 0, 255).astype(np.uint8)


def image_variants(gray: np.ndarray):
    """The image in several versions, cheapest first: (name, image, scale).

    Each version helps against a different problem: the plain one is the most precise;
    stretching fixes dark and low-contrast images; half size makes blur and noise
    smaller relative to the squares; CLAHE (local contrast) evens out uneven light.
    Corner positions found at another scale are divided by `scale` to get camera pixels.
    """
    yield "plain", gray, 1.0
    stretched = _stretch(gray)
    yield "stretched", stretched, 1.0
    yield "stretched half size", cv2.resize(stretched, None, fx=0.5, fy=0.5,
                                            interpolation=cv2.INTER_AREA), 0.5
    yield "stretched + CLAHE", cv2.createCLAHE(3.0, (8, 8)).apply(stretched), 1.0


def _sub_pixel(gray: np.ndarray, points: np.ndarray, window: int = 6) -> np.ndarray:
    """Refine corner positions to sub-pixel accuracy on the full-size image."""
    refined = points.reshape(-1, 1, 2).astype(np.float32).copy()
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    cv2.cornerSubPix(gray, refined, (window, window), (-1, -1), criteria)
    return refined.reshape(points.shape)


def _detect_grid(image: np.ndarray, size: tuple[int, int]) -> np.ndarray | None:
    """Corners of a size=(columns, rows) grid as a (rows, columns, 2) array, or None."""
    try:
        found, corners = cv2.findChessboardCornersSB(image, size, cv2.CALIB_CB_EXHAUSTIVE)
    except cv2.error:
        return None
    return corners.reshape(size[1], size[0], 2) if found else None


def find_inner_corners(gray: np.ndarray) -> tuple[np.ndarray, str]:
    """The full 7x7 grid of inner corners, as ((7, 7, 2) array, which image version worked).

    Raises AutoCalibrationError if no version of the image shows all 49.
    """
    for name, image, scale in image_variants(gray):
        grid = _detect_grid(image, (GRID, GRID))
        if grid is not None:
            corners = grid / scale
            if scale != 1.0:
                corners = _sub_pixel(gray, corners)
            return corners, name
    raise AutoCalibrationError("Couldn't find the 7x7 inner corners of the board.")


def lattice_points(columns, rows, offset=(0, 0)) -> np.ndarray:
    """Ideal positions, in squares from a board corner, of a block of inner corners
    (row-major). The inner corner (row r, column c) of the whole 7x7 grid is at (c+1, r+1)."""
    return np.array([[c + offset[0] + 1, r + offset[1] + 1]
                     for r in range(rows) for c in range(columns)], np.float32)


def _to_image(homography: np.ndarray, lattice: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(lattice.reshape(-1, 1, 2).astype(np.float32),
                                    homography).reshape(-1, 2)


_SAMPLE_OFFSETS = np.array([[-.3, -.3], [.3, -.3], [-.3, .3], [.3, .3]])
_SQUARE_CENTRES = np.array([[col + .5, row + .5] for row in range(8) for col in range(8)])
_SQUARE_SIGNS = np.array([1.0 if (row + col) % 2 == 0 else -1.0 for row in range(8) for col in range(8)])


def checker_alternation(gray: np.ndarray, homography: np.ndarray) -> float:
    """How well the 8x8 board that `homography` predicts alternates light and dark (0..1).

    Each square is sampled near its four corners, away from the piece in its middle.
    The squares should alternate: +1, -1, +1... in both directions. A board placed one
    square too far out has a ring of border or table that doesn't alternate, which
    lowers the score. Squares predicted outside the image are skipped.
    """
    blurred = cv2.GaussianBlur(gray, (0, 0), 1.5)
    height, width = gray.shape
    points = _to_image(homography, (_SQUARE_CENTRES[:, None, :] + _SAMPLE_OFFSETS[None]).reshape(-1, 2))
    points = points.reshape(64, 4, 2)
    inside = ((points[..., 0] >= 0) & (points[..., 0] <= width - 1)
              & (points[..., 1] >= 0) & (points[..., 1] <= height - 1)).all(axis=1)
    if inside.sum() < 40:
        return 0.0
    xs = np.clip(np.rint(points[..., 0]).astype(int), 0, width - 1)
    ys = np.clip(np.rint(points[..., 1]).astype(int), 0, height - 1)
    tones = blurred[ys, xs].mean(axis=1)[inside].astype(np.float64)
    signs = _SQUARE_SIGNS[inside]
    tones -= tones.mean()
    spread = np.abs(tones).sum()
    return float(abs((signs * tones).sum()) / spread) if spread > 0 else 0.0


def correct_shift(gray: np.ndarray, homography: np.ndarray) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Slide a hypothesis by up to one square if that makes the squares alternate better.

    The detector sometimes returns a block of corners that is one row or column off
    (leaning pieces or a border create look-alike junctions). Such a lattice still sits
    on real corners for most of its points, so checking junctions can't see it, but its
    8x8 board includes a ring of border, which doesn't alternate. Returns
    (homography, alternation score, shift used); (0, 0) means no change was needed.
    """
    best = (checker_alternation(gray, homography), 0, 0, homography)
    base_score = best[0]
    for shift_x in (-1, 0, 1):
        for shift_y in (-1, 0, 1):
            if (shift_x, shift_y) == (0, 0):
                continue
            translate = np.array([[1, 0, shift_x], [0, 1, shift_y], [0, 0, 1]], np.float64)
            candidate = homography @ translate
            outline = _board_outline(candidate)
            if check_board_shape(outline, gray.shape) is not None:
                continue
            score = checker_alternation(gray, candidate)
            if score > best[0]:
                best = (score, shift_x, shift_y, candidate)
    score, shift_x, shift_y, corrected = best
    if score - base_score < MIN_PLACEMENT_MARGIN:   # only move for a clear improvement
        return homography, base_score, (0, 0)
    return corrected, score, (shift_x, shift_y)


def refine_homography(gray: np.ndarray, homography: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Check all 49 predicted inner corners against the image and refit on the good ones.

    For each predicted corner: move it to the nearest sub-pixel corner, then require
    an X junction there (the squares around it are light-dark / dark-light, in the
    checkerboard's alternation). The homography is then refitted with RANSAC on the
    corners that passed. Returns (new homography, corners verified, inliers of the fit).
    """
    lattice = lattice_points(GRID, GRID)
    predicted = _to_image(homography, lattice)
    blurred = cv2.GaussianBlur(gray, (0, 0), 1.2).astype(np.float32)
    height, width = gray.shape
    candidates = []
    for (u, v), guess in zip(lattice, predicted):
        axis_u = _to_image(homography, np.array([[u + .25, v]]))[0] - guess   # a quarter square
        axis_v = _to_image(homography, np.array([[u, v + .25]]))[0] - guess
        size = float(np.hypot(*axis_u) * 4)                                   # one square, px
        window = int(max(4, min(12, 0.2 * size)))
        if not (window + 2 < guess[0] < width - window - 3 and window + 2 < guess[1] < height - window - 3):
            continue
        point = _sub_pixel(gray, guess[None, :], window)[0]
        if np.hypot(*(point - guess)) > 0.3 * size:
            continue
        samples = [cv2.getRectSubPix(blurred, (3, 3), tuple(point + su * axis_u + sv * axis_v))[1, 1]
                   for su, sv in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
        junction = (samples[0] + samples[2] - samples[1] - samples[3]) / 2   # X: diagonals agree
        expected = 1.0 if (int(u) + int(v)) % 2 == 0 else -1.0
        candidates.append((u, v, point, junction * expected, size))
    if len(candidates) < MIN_VERIFIED_CORNERS:
        return homography, 0, 0
    polarity = 1.0 if sum(c[3] for c in candidates) >= 0 else -1.0
    strength = max(abs(c[3]) for c in candidates)
    good = [c for c in candidates if c[3] * polarity > max(6.0, 0.25 * strength)]
    if len(good) < MIN_VERIFIED_CORNERS:
        return homography, len(good), 0
    refit, mask = cv2.findHomography(np.array([[c[0], c[1]] for c in good], np.float32),
                                     np.array([c[2] for c in good], np.float32), cv2.RANSAC, 1.5)
    if refit is None:
        return homography, len(good), 0
    return refit, len(good), int(mask.sum())


def _board_outline(homography: np.ndarray) -> np.ndarray:
    board = np.array([[0, 0], [8, 0], [8, 8], [0, 8]], np.float32)
    return _to_image(homography, board)


def check_board_shape(outline: np.ndarray, image_shape) -> str | None:
    """Reason why `outline` (4 board corners, any order) can't be the board, or None."""
    quad = order_clockwise(outline)
    if not np.isfinite(quad).all() or not cv2.isContourConvex(quad.astype(np.float32).reshape(-1, 1, 2)):
        return "the detected outline isn't a convex quadrilateral"
    area = cv2.contourArea(quad.astype(np.float32))
    if area < MIN_BOARD_AREA * image_shape[0] * image_shape[1]:
        return "the detected board is far too small"
    sides = [np.hypot(*(quad[i] - quad[(i + 1) % 4])) for i in range(4)]
    if max(sides) / max(min(sides), 1e-6) > MAX_SIDE_RATIO:
        return "the detected outline is too stretched to be a square board"
    return None


def _find_partial(gray: np.ndarray):
    """A partial grid placed inside the 7x7 grid. Returns (homography, description) or None.

    Smaller grids (some corners hidden by pieces, a hand or glare) are searched from
    the biggest size down. A w x h grid can sit in (7-w+1) x (7-h+1) places inside the
    board; each placement is a hypothesis, judged by how well it makes the 64 squares
    alternate light and dark (checker_alternation). The best one must be good and clearly
    ahead of the next.
    """
    for name, image, scale in image_variants(gray):
        if scale != 1.0:
            continue  # partial grids are only searched at full size: precise, and fast enough
        for columns, rows in PARTIAL_SIZES:
            grid = _detect_grid(image, (columns, rows))
            if grid is None:
                continue
            points = grid.reshape(-1, 2)
            scored = []
            for dx in range(GRID - columns + 1):
                for dy in range(GRID - rows + 1):
                    homography, _ = cv2.findHomography(lattice_points(columns, rows, (dx, dy)), points)
                    if homography is None:
                        continue
                    outline = _board_outline(homography)
                    if check_board_shape(outline, gray.shape) is not None:
                        continue
                    scored.append((checker_alternation(gray, homography), dx, dy, homography))
            scored.sort(key=lambda entry: -entry[0])
            if not scored or scored[0][0] < MIN_PLACEMENT_SCORE:
                continue
            if len(scored) > 1 and scored[0][0] - scored[1][0] < MIN_PLACEMENT_MARGIN:
                continue  # can't tell where in the board this block of corners is
            score, dx, dy, homography = scored[0]
            return homography, (f"partial grid {columns}x{rows} ({name}), placed at "
                                f"({dx}, {dy}), squares alternate {score:.2f}")
    return None


def locate_board(gray: np.ndarray) -> tuple[np.ndarray, str]:
    """The 4 outer corners of the playing area (unordered) and how they were found."""
    try:
        inner, how = find_inner_corners(gray)
        grid = lattice_points(GRID, GRID)
        homography, _ = cv2.findHomography(grid, inner.reshape(-1, 2).astype(np.float32))
        description = f"full 7x7 grid ({how})"
    except AutoCalibrationError:
        partial = _find_partial(gray)
        if partial is None:
            raise AutoCalibrationError(
                "Couldn't find the board's grid. Make sure the whole board is in view, "
                "evenly lit, without glare or hands over it, and sharply focused.") from None
        homography, description = partial

    homography, alternation, shift = correct_shift(gray, homography)
    if shift != (0, 0):
        description += f", slid by {shift} (squares alternate {alternation:.2f})"

    refined, verified, inliers = refine_homography(gray, homography)
    if verified:
        if inliers < MIN_INLIERS or inliers < MIN_INLIER_FRACTION * verified:
            raise AutoCalibrationError(
                f"The corners found don't fit one flat board ({inliers} of {verified} agree). "
                "Check for glare, or pieces that are not on their squares.")
        homography = refined
        description += f", {inliers}/49 corners confirmed"
    alternation = checker_alternation(gray, homography)
    description += f", squares alternate {alternation:.2f}"
    outline = _board_outline(homography)
    problem = check_board_shape(outline, gray.shape)
    if problem:
        raise AutoCalibrationError(f"Found a grid but {problem}.")
    return outline, description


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

def orientation_from_saved(clockwise: np.ndarray, saved: np.ndarray) -> int | None:
    """Index in WHITE_SIDES that makes the corner names agree with a SAVED calibration
    (4x2, a1/h1/h8/a8), or None if the saved board isn't where this one is.

    For when the pieces can't tell (mid-game, or no pieces): if the camera and the board
    haven't moved much, the old names still apply. Four orientations are tried; the
    board must match one within SNAP_TOLERANCE squares on average, and that one must
    be clearly better than the others (it always is, unless the board is tiny).
    """
    side = np.mean([np.hypot(*(clockwise[i] - clockwise[(i + 1) % 4])) for i in range(4)])
    distances = [float(np.mean(np.hypot(*(name_corners(clockwise, k) - saved).T))) for k in range(4)]
    best = int(np.argmin(distances))
    if distances[best] > SNAP_TOLERANCE * side / 8:
        return None
    return best


def find_board(image: np.ndarray, saved: np.ndarray | None = None) -> AutoCalibration:
    """Find the board corners and orientation in a camera image (BGR or grey).

    saved: the previous calibration (4x2, a1/h1/h8/a8), only used to name the corners
    when the pieces can't (see orientation_from_saved).
    Raises AutoCalibrationError with an explanation if it can't.
    """
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = gray.astype(np.uint8)

    outline, detail = locate_board(gray)
    clockwise = order_clockwise(outline)

    warnings = []
    try:
        brightness, texture = square_stats(warp_to_square(gray, clockwise))
        white_index, warnings = white_side_from_stats(brightness, texture)
    except AutoCalibrationError:
        white_index = orientation_from_saved(clockwise, saved) if saved is not None else None
        if white_index is None:
            raise
        warnings = ["No pieces on their starting ranks to look at: the corner names "
                    "come from the previous calibration. Check a1 before accepting."]
        detail += "; orientation from the saved calibration"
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

    return AutoCalibration(corners, WHITE_SIDES[white_index], warnings, detail)
