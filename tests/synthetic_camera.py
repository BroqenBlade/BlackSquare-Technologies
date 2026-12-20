"""Synthetic webcam frames of a chessboard with realistic problems, for testing the
automatic calibration (vision/auto_calibrate.py). No camera needed.

A top-down board (green/white squares, white border, pieces) is drawn, optionally with
tall pieces that lean and hide neighbouring corners, then warped into a 1280x720 frame
with a perspective like the real setup (board filling most of the frame), then degraded:
noise, blur, brightness gradient, glare, a hand, JPEG compression, low contrast, darkness.
"""

import cv2
import numpy as np

CANVAS = 1000   # top-down canvas: 100 px border + 8 x 100 px squares
LIGHT, DARK = (235, 235, 235), (80, 110, 20)           # BGR: white and green squares
WHITE_PIECE, BLACK_PIECE = (200, 225, 235), (30, 30, 30)
BOARD_CORNERS = np.float32([[100, 900], [900, 900], [900, 100], [100, 100]])  # a1 h1 h8 a8

# Close to the real set-up (calibration.json): the board nearly fills the frame.
REAL_QUAD = np.float32([[219, 38], [931, 31], [903, 694], [248, 702]])   # TL TR BR BL of the canvas
ROWS_WITH_PIECES = (0, 1, 6, 7)


def render_top_down(lean: float = 0.0, pieces=True, border=245, light=LIGHT, dark=DARK) -> np.ndarray:
    """The board seen from above. lean > 0 draws each piece with a stem leaning down the
    image (towards the camera), as tall pieces look from an oblique camera: they hide the
    corners next to them."""
    img = np.full((CANVAS, CANVAS, 3), border, np.uint8)
    for file_index in range(8):
        for rank_index in range(8):
            x, y = 100 + 100 * file_index, 100 + 100 * (7 - rank_index)
            img[y:y + 100, x:x + 100] = light if (file_index + rank_index) % 2 == 1 else dark
    if pieces:
        for file_index in range(8):
            for rank_index in ROWS_WITH_PIECES:
                x, y = 100 + 100 * file_index, 100 + 100 * (7 - rank_index)
                color = WHITE_PIECE if rank_index < 2 else BLACK_PIECE
                cx, cy = x + 50, y + 50
                tall = lean * (1.5 if file_index in (3, 4) and rank_index in (0, 7) else 1.0)
                for t in np.linspace(0, 1, 6) if tall else [0]:
                    c = (cx, int(cy + t * 55 * tall))
                    cv2.circle(img, c, 30, (90, 90, 90), -1)
                    cv2.circle(img, c, 26, color, -1)
    return img


def to_camera(top_down: np.ndarray, quad=REAL_QUAD, size=(1280, 720)):
    """Warp the canvas into a camera frame. Returns (frame, matrix)."""
    canvas_quad = np.float32([[0, 0], [CANVAS, 0], [CANVAS, CANVAS], [0, CANVAS]])
    matrix = cv2.getPerspectiveTransform(canvas_quad, quad)
    frame = cv2.warpPerspective(top_down, matrix, size, borderValue=(190, 195, 200))
    return frame, matrix


def rotate_points(points: np.ndarray, k: int) -> np.ndarray:
    """Where points move under np.rot90(image, k) (quarter turns counterclockwise)."""
    for _ in range(k):
        points = np.stack([points[:, 1], CANVAS - points[:, 0]], axis=1)
    return points


def make_frame(k=0, lean=0.0, quad=REAL_QUAD, **board_options):
    """(frame, true a1/h1/h8/a8 corners in the frame); White at the side given by k."""
    top_down = np.ascontiguousarray(np.rot90(render_top_down(lean, **board_options), k))
    frame, matrix = to_camera(top_down, quad)
    truth = cv2.perspectiveTransform(rotate_points(BOARD_CORNERS, k).reshape(-1, 1, 2), matrix)
    return frame, truth.reshape(4, 2)


# ------------------------------------------------------------------------- degradations

def add_noise(frame, sigma, rng):
    return np.clip(frame + rng.normal(0, sigma, frame.shape), 0, 255).astype(np.uint8)


def blur(frame, sigma):
    return cv2.GaussianBlur(frame, (0, 0), sigma)


def gradient(frame, strength):
    """Light falling off from one side (e.g. a lamp at the left): x1 .. x(1-strength)."""
    ramp = np.linspace(1.0, 1.0 - strength, frame.shape[1], dtype=np.float32)[None, :, None]
    return np.clip(frame.astype(np.float32) * ramp, 0, 255).astype(np.uint8)


def glare(frame, center, radius, strength=0.8):
    """A bright reflection (soft white blob)."""
    yy, xx = np.mgrid[0:frame.shape[0], 0:frame.shape[1]]
    blob = np.exp(-((xx - center[0]) ** 2 + (yy - center[1]) ** 2) / (2 * radius ** 2))
    out = frame.astype(np.float32) + 255 * strength * blob[:, :, None]
    return np.clip(out, 0, 255).astype(np.uint8)


def hand(frame, rect, color=(150, 170, 200)):
    """A skin-coloured rectangle over part of the board."""
    out = frame.copy()
    x0, y0, x1, y1 = rect
    out[y0:y1, x0:x1] = color
    return out


def jpeg(frame, quality):
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def low_contrast(frame, factor):
    return np.clip(128 + (frame.astype(np.float32) - 128) * factor, 0, 255).astype(np.uint8)


def darken(frame, factor):
    return (frame.astype(np.float32) * factor).astype(np.uint8)
