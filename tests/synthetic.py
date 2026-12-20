"""Synthetic top-down board images for tests (no camera): a light/dark checkerboard with
a white or black disc on each occupied square, as the warped camera view would show."""

import chess
import cv2
import numpy as np

from vision.board_view import BOARD_PX, square_center

# BGR. Bright enough to stay below 255 after a lighting boost of ~25% (no clipping).
LIGHT, DARK = (160, 180, 165), (60, 100, 75)
WHITE_PIECE, BLACK_PIECE = (200, 200, 200), (30, 30, 30)


def render_position(board: chess.Board, brightness: float = 1.0) -> np.ndarray:
    """800x800 float32 image of `board`. brightness multiplies every pixel."""
    img = np.zeros((BOARD_PX, BOARD_PX, 3), np.uint8)
    for square in chess.SQUARES:
        file_index, rank_index = chess.square_file(square), chess.square_rank(square)
        cx, cy = square_center(chess.square_name(square))
        color = LIGHT if (file_index + rank_index) % 2 == 1 else DARK
        img[cy - 50:cy + 50, cx - 50:cx + 50] = color
        piece = board.piece_at(square)
        if piece:
            cv2.circle(img, (cx, cy), 30, WHITE_PIECE if piece.color else BLACK_PIECE, -1)
    return np.clip(img.astype(np.float32) * brightness, 0, 255)
