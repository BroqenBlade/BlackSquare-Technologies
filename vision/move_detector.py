"""Detect the move played by comparing two snapshots of the board (see DECISIONS.md, D1).

The idea in three steps:
  1. Snapshot: average a few frames and warp them to the 800x800 top-down view.
     Averaging removes most of the camera's pixel noise.
  2. Change score: for each square, measure how much its centre circle changed
     between the previous snapshot and the new one.
  3. Matching: for every legal move, python-chess tells us which squares that move
     changes. The move whose squares changed most, while every other square stayed
     calm, is the move that was played.

Steps 1-2 are image processing (OpenCV). Step 3, match_move(), only needs a
chess.Board and a dict of scores, so it can be unit tested without a camera.
"""

import statistics
from dataclasses import dataclass, field

import chess
import cv2
import numpy as np

from vision.board_view import SAMPLE_RADIUS, SQUARE_PX, square_center, square_top_left, warp_frame
from vision.camera import read_frame

# Change scores are mean absolute pixel differences, from 0 (identical) to 255.
# A piece appearing or leaving usually scores well above 30; camera noise after
# averaging stays below about 5. These are starting values: tune them on the real board.
MIN_CHANGE = 20.0   # every square of the move must have changed at least this much
MIN_MARGIN = 10.0   # ...and at least this much more than any square outside the move
FRAMES_TO_AVERAGE = 5

# Square names in python-chess order: a1, b1, ..., h1, a2, ..., h8.
SQUARE_NAMES = list(chess.SQUARE_NAMES)


# --------------------------------------------------------------------------- snapshots

def take_snapshot(cap, matrix, n: int = FRAMES_TO_AVERAGE) -> np.ndarray:
    """Average n camera frames and warp the result to the top-down board view.

    Returns a float32 image of shape (800, 800, 3).
    """
    read_frame(cap)  # discard one frame, in case the driver had an old one queued
    total = None
    for _ in range(n):
        frame = read_frame(cap).astype(np.float32)
        total = frame if total is None else total + frame
    return warp_frame(total / n, matrix)


# ------------------------------------------------------------------------ change scores

def _build_circle_masks() -> dict[str, tuple[slice, slice, np.ndarray]]:
    """For each square: the slices of its bounding box and a boolean circle mask."""
    size = 2 * SAMPLE_RADIUS + 1
    yy, xx = np.mgrid[0:size, 0:size]
    circle = (xx - SAMPLE_RADIUS) ** 2 + (yy - SAMPLE_RADIUS) ** 2 <= SAMPLE_RADIUS ** 2
    masks = {}
    for name in SQUARE_NAMES:
        cx, cy = square_center(name)
        rows = slice(cy - SAMPLE_RADIUS, cy + SAMPLE_RADIUS + 1)
        cols = slice(cx - SAMPLE_RADIUS, cx + SAMPLE_RADIUS + 1)
        masks[name] = (rows, cols, circle)
    return masks


_CIRCLE_MASKS = _build_circle_masks()


def square_change_scores(before: np.ndarray, after: np.ndarray) -> dict[str, float]:
    """How much each square's centre circle changed between two top-down snapshots.

    Score = mean absolute colour difference inside the circle, minus the median
    score of the whole board. Most squares don't change during a move, so the median
    measures the background change (noise, or the light getting slightly brighter
    or darker everywhere). Subtracting it leaves only the real local changes.
    """
    # A light blur makes the comparison less sensitive to noise and to a piece
    # sitting a pixel or two off from where it was.
    before = cv2.GaussianBlur(before.astype(np.float32), (5, 5), 0)
    after = cv2.GaussianBlur(after.astype(np.float32), (5, 5), 0)
    diff = np.abs(after - before).mean(axis=2)  # average over the 3 colour channels

    raw = {name: float(diff[rows, cols][circle].mean())
           for name, (rows, cols, circle) in _CIRCLE_MASKS.items()}
    baseline = statistics.median(raw.values())
    return {name: max(0.0, value - baseline) for name, value in raw.items()}


# ----------------------------------------------------------------------------- matching

def squares_changed_by(board: chess.Board, move: chess.Move) -> set[str]:
    """The squares whose contents differ before and after the move.

    This handles every special case automatically: a normal move or capture gives
    2 squares, en passant 3 (the captured pawn is not on the destination square),
    castling 4 (king and rook both move).
    """
    after = board.copy(stack=False)
    after.push(move)
    return {chess.square_name(sq) for sq in chess.SQUARES
            if board.piece_at(sq) != after.piece_at(sq)}


@dataclass
class MoveMatch:
    """Result of match_move()."""
    move: chess.Move | None          # the detected move, or None if nothing matched well
    margin: float                    # best candidate: weakest move square minus strongest other square
    squares: set[str]                # squares of the best candidate (even if rejected)
    reason: str                      # human-readable explanation
    candidates: list[tuple[chess.Move, float]] = field(default_factory=list)  # top 3 (move, margin)


def match_move(board: chess.Board, scores: dict[str, float],
               min_change: float = MIN_CHANGE, min_margin: float = MIN_MARGIN) -> MoveMatch:
    """Find the legal move that best explains the change scores.

    For each legal move we compare two numbers:
      - weakest_in:    the lowest score among the squares the move changes,
      - strongest_out: the highest score among all other squares.
    margin = weakest_in - strongest_out. A large positive margin means "all of this
    move's squares changed, and nothing else did". Using the *weakest* square inside
    and the *strongest* outside is deliberately strict: e.g. castling only wins if
    all 4 of its squares changed, and a plain rook move loses because the king's
    squares changed too.

    Promotions are only considered to a queen (auto-queen, for now).
    The move is accepted only if weakest_in >= min_change and margin >= min_margin.
    """
    ranked = []
    for move in board.legal_moves:
        if move.promotion not in (None, chess.QUEEN):
            continue
        squares = squares_changed_by(board, move)
        weakest_in = min(scores[s] for s in squares)
        strongest_out = max(scores[s] for s in SQUARE_NAMES if s not in squares)
        ranked.append((weakest_in - strongest_out, weakest_in, move, squares))

    if not ranked:
        return MoveMatch(None, 0.0, set(), "No legal moves: the game is over.")

    ranked.sort(key=lambda entry: entry[0], reverse=True)
    margin, weakest_in, move, squares = ranked[0]
    candidates = [(m, mg) for mg, _, m, _ in ranked[:3]]
    san = board.san(move)

    if weakest_in < min_change:
        reason = (f"Not enough change: best candidate {san} has a square that changed only "
                  f"{weakest_in:.1f} (need {min_change:.0f}).")
        return MoveMatch(None, margin, squares, reason, candidates)
    if margin < min_margin:
        reason = (f"Ambiguous: best candidate {san}, but other squares changed almost as much "
                  f"(margin {margin:.1f}, need {min_margin:.0f}).")
        return MoveMatch(None, margin, squares, reason, candidates)
    return MoveMatch(move, margin, squares, f"Detected {san} (margin {margin:.1f}).", candidates)


# ------------------------------------------------------------------------------ display

HEATMAP_FULL_SCALE = 3 * MIN_CHANGE  # score shown as full red


def draw_heatmap(view: np.ndarray, scores: dict[str, float], highlight: set[str] = frozenset()) -> None:
    """Tint each square by its change score (in place) and print the score.

    Unchanged squares stay clear; the more a square changed, the more strongly it is
    tinted, from blue to red. Squares in `highlight` (the detected move) get a white frame.
    """
    for name, score in scores.items():
        level = min(score / HEATMAP_FULL_SCALE, 1.0)
        x, y = square_top_left(name)
        roi = view[y:y + SQUARE_PX, x:x + SQUARE_PX]
        if level > 0:
            pixel = np.uint8([[[int(level * 255)]]])
            color = cv2.applyColorMap(pixel, cv2.COLORMAP_JET)[0, 0].astype(np.float32)
            alpha = 0.65 * level
            roi[:] = ((1 - alpha) * roi + alpha * color).astype(view.dtype)
        cv2.putText(view, f"{score:.0f}", (x + 5, y + SQUARE_PX - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(view, f"{score:.0f}", (x + 5, y + SQUARE_PX - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1, cv2.LINE_AA)
        if name in highlight:
            cv2.rectangle(view, (x + 2, y + 2), (x + SQUARE_PX - 3, y + SQUARE_PX - 3),
                          (255, 255, 255), 3)
