"""Detect the move played by comparing two snapshots of the board (see DECISIONS.md, D1).

The idea in three steps:
  1. Snapshot: average a few frames and warp them to the 800x800 top-down view.
     Averaging removes most of the camera's pixel noise.
  2. Change score: for each square, measure how much its centre circle changed
     between the previous snapshot and the new one, after correcting for lighting.
  3. Matching: for every legal move, python-chess tells us which squares that move
     changes. Each move gets a score from the change scores of its squares, and the
     best-scoring move is applied if it is clearly ahead of the runner-up.

Steps 1-2 are image processing (OpenCV). Step 3, match_move(), only needs a
chess.Board and a dict of scores, so it can be unit tested without a camera.

All tuning values are the constants just below.
"""

import math
import statistics
from dataclasses import dataclass, field

import chess
import cv2
import numpy as np

from vision.board_view import SAMPLE_RADIUS, SQUARE_PX, square_center, square_top_left, warp_frame
from vision.camera import average_frames

# =============================================================================== TUNING
# Change scores are mean absolute pixel differences, from 0 (identical) to 255.
# On the real board, moved pieces score about 20-140; noise stays mostly under 10.

FRAMES_TO_AVERAGE = 5        # frames averaged into each snapshot
LIGHTING_WINDOW = 2          # lighting is estimated over (2*this+1)^2 squares around each square

# --- Which move? -----------------------------------------------------------------------
NOISE_LEVEL = 10.0           # a square counts as "changed" above this. A move qualifies only
                             # if ALL its squares changed; its score is the sum of
                             # (square score - NOISE_LEVEL) over its squares.
MIN_SCORE_GAP = 20.0         # apply the best move if it beats the runner-up by this much...
MIN_SCORE_RATIO = 1.5        # ...or if its score is at least this many times the runner-up's.
                             # Otherwise the two are too close: reject and show both.

# --- How sure? (only decides whether the "low confidence" warning is shown) -------------
CONFIDENT_SQUARE_CHANGE = 20.0   # every square of the move changed at least this much, and
CONFIDENT_MARGIN = 10.0          # its weakest square beat every other square by this much.
# =======================================================================================

# Square names in python-chess order: a1, b1, ..., h1, a2, ..., h8.
SQUARE_NAMES = list(chess.SQUARE_NAMES)


# --------------------------------------------------------------------------- snapshots

def take_snapshot(cap, matrix, n: int = FRAMES_TO_AVERAGE) -> np.ndarray:
    """Average n camera frames and warp the result to the top-down board view.

    Returns a float32 image of shape (800, 800, 3).
    """
    return warp_frame(average_frames(cap, n), matrix)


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


def local_lighting_gain(before_means: np.ndarray, after_means: np.ndarray,
                        window: int = LIGHTING_WINDOW) -> np.ndarray:
    """How much brighter (>1) or darker (<1) the light got around each square (8x8 array).

    A lighting change *multiplies* brightness: a white square gets brighter by more grey
    levels than a green one. So we estimate a gain per square: the median of the
    after/before brightness ratios of the squares around it (a 5x5 block by default).
    The median ignores the few squares where a piece really moved, so their change
    is kept, while a shadow or a brightness drift shared by the neighbours is removed.
    """
    ratio = (after_means + 1.0) / (before_means + 1.0)
    gain = np.ones((8, 8))
    for r in range(8):
        for f in range(8):
            block = ratio[max(0, r - window):r + window + 1, max(0, f - window):f + window + 1]
            gain[r, f] = np.median(block)
    return gain


def square_change_scores(before: np.ndarray, after: np.ndarray) -> dict[str, float]:
    """How much each square's centre circle changed between two top-down snapshots.

    1. A light blur reduces noise and the effect of a piece sitting a pixel off.
    2. Lighting correction: the 'after' circle is divided by the local lighting gain
       (see local_lighting_gain), so a brightness drift or a moving shadow doesn't
       look like a change.
    3. Score = mean absolute colour difference inside the circle.
    4. Minus the median score of the board: most squares don't change during a move,
       so the median is what's left of the background noise.
    """
    before = cv2.GaussianBlur(before.astype(np.float32), (5, 5), 0)
    after = cv2.GaussianBlur(after.astype(np.float32), (5, 5), 0)

    pixels = {name: (before[rows, cols][circle], after[rows, cols][circle])
              for name, (rows, cols, circle) in _CIRCLE_MASKS.items()}
    before_means, after_means = np.zeros((8, 8)), np.zeros((8, 8))
    for name, (b, a) in pixels.items():
        sq = chess.parse_square(name)
        before_means[chess.square_rank(sq), chess.square_file(sq)] = b.mean()
        after_means[chess.square_rank(sq), chess.square_file(sq)] = a.mean()
    gain = local_lighting_gain(before_means, after_means)

    raw = {}
    for name, (b, a) in pixels.items():
        sq = chess.parse_square(name)
        g = gain[chess.square_rank(sq), chess.square_file(sq)]
        raw[name] = float(np.abs(a / g - b).mean())
    baseline = statistics.median(raw.values())
    return {name: max(0.0, value - baseline) for name, value in raw.items()}


def top_changes(scores: dict[str, float], n: int = 5) -> str:
    """'a3 107, f8 24, h1 15' — the most-changed squares, for printing."""
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:n]
    return ", ".join(f"{name} {value:.0f}" for name, value in ranked)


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
    move: chess.Move | None          # the move to apply, or None if rejected
    confident: bool                  # False -> apply, but show a "low confidence" warning
    score: float                     # best candidate's score
    squares: set[str]                # best candidate's squares (even if rejected)
    reason: str                      # human-readable explanation
    runner_up: chess.Move | None = None
    candidates: list[tuple[chess.Move, float]] = field(default_factory=list)  # top 3 (move, score)


def match_move(board: chess.Board, scores: dict[str, float]) -> MoveMatch:
    """Find the legal move that best explains the change scores.

    1. Each legal move qualifies only if every square it changes (from, to, plus the
       rook for castling or the captured pawn for en passant) has a score above
       NOISE_LEVEL. Without this, moves touching more squares would always win
       (castling over a plain rook move), and a removed piece would be "explained"
       by moving it to some square that didn't change.
    2. Its score = sum over its squares of (square score - NOISE_LEVEL).
    3. The best move is applied if it beats the runner-up by MIN_SCORE_GAP, or by a
       factor MIN_SCORE_RATIO. Otherwise it's ambiguous: rejected, both are named.
    4. Unrelated squares (e.g. lighting noise on h1) don't cause a rejection; they
       only lower the confidence (see CONFIDENT_*).

    Promotions are only considered to a queen (auto-queen, for now).
    """
    ranked = []
    for move in board.legal_moves:
        if move.promotion not in (None, chess.QUEEN):
            continue
        squares = squares_changed_by(board, move)
        values = [scores[s] for s in squares]
        if min(values) < NOISE_LEVEL:
            continue  # this move would have changed a square that stayed the same
        ranked.append((sum(v - NOISE_LEVEL for v in values), move, squares))

    if not ranked:
        return MoveMatch(None, False, 0.0, set(),
                         "No legal move explains the change "
                         f"(most changed: {top_changes(scores, 3)}).")

    ranked.sort(key=lambda entry: entry[0], reverse=True)
    score, move, squares = ranked[0]
    candidates = [(m, s) for s, m, _ in ranked[:3]]
    san = board.san(move)

    runner_up = None
    if len(ranked) > 1:
        runner_score, runner_up, _ = ranked[1]
        gap = score - runner_score
        ratio = score / runner_score if runner_score > 0 else math.inf
        if gap < MIN_SCORE_GAP and ratio < MIN_SCORE_RATIO:
            other = board.san(runner_up)
            return MoveMatch(None, False, score, squares,
                             f"Ambiguous: {san} ({score:.0f}) or {other} ({runner_score:.0f})?",
                             runner_up, candidates)

    weakest_in = min(scores[s] for s in squares)
    strongest_out = max(scores[s] for s in SQUARE_NAMES if s not in squares)
    confident = (weakest_in >= CONFIDENT_SQUARE_CHANGE
                 and weakest_in - strongest_out >= CONFIDENT_MARGIN)
    if confident:
        reason = f"Detected {san} (score {score:.0f})."
    else:
        reason = (f"Applied {san} (low confidence): weakest square {weakest_in:.0f}, "
                  f"strongest other square {strongest_out:.0f}.")
    return MoveMatch(move, confident, score, squares, reason, runner_up, candidates)


# ------------------------------------------------------------------------------ display

HEATMAP_FULL_SCALE = 3 * CONFIDENT_SQUARE_CHANGE  # score shown as full red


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
