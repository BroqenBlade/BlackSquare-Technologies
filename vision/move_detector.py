"""Detect the move played by comparing two snapshots of the board (see DECISIONS.md, D1).

The idea in three steps:
  1. Snapshot: average a few frames and warp them to the 800x800 top-down view.
     Averaging removes most of the camera's pixel noise.
  2. Change score: for each square, measure how much its centre circle changed
     between the previous snapshot and the new one, after correcting for lighting.
  3. Matching: every candidate (one legal move, or Stockfish's move followed by one
     legal reply) is played on a copy of the board. Comparing that position with the
     one at the reference snapshot predicts which squares should look different and
     which should look the same. The candidate whose prediction agrees best with the
     observed change scores wins, if it is clearly ahead of the runner-up.
     Against Stockfish, one snapshot holds two moves (Stockfish's, played by the
     human, then the human's reply): see match_engine_then_reply.

Steps 1-2 are image processing (OpenCV). Step 3 only needs a chess.Board and a dict
of scores, so it can be unit tested without a camera.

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
NOISE_LEVEL = 10.0           # lowest "a square changed" threshold. It rises on a noisy board
NOISE_SIGMAS = 4.0           # (threshold = median + this many robust std-devs of all scores).
                             # A candidate is dropped if a square it must change is below it.
FULL_CHANGE = 40.0           # a score this high (or half the strongest change, if lower, but
                             # never below 2 x the threshold) counts as a complete change;
                             # weaker scores count as partial (see change_levels).
OCCUPANCY_WEIGHT = 1.0       # weight of "the classifier sees another occupant than the candidate
                             # predicts" against one wrongly changed / unchanged square.
CONFIDENT_OCCUPANCY_ERROR = 0.5  # a total occupancy mismatch above this -> low confidence.
AMBIGUITY_MARGIN = 0.5       # apply the best candidate only if its error is lower than the
                             # runner-up's by at least this (in "squares": 1.0 = one square
                             # wrongly changed / unchanged). Otherwise reject and show both.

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
    return squares_changed_by_moves(board, [move])


def squares_changed_by_moves(board: chess.Board, moves: list[chess.Move]) -> set[str]:
    """The squares that should LOOK different after playing `moves` in order.

    Comparing only the start and the end is what the camera sees too: e.g. if
    Stockfish's knight goes to f6 and the human then takes it there, f6 goes from
    empty to the human's piece, and g8 from knight to empty.

    A square counts as changed when its occupant's COLOUR differs (empty / white /
    black), not the piece type: if a black pawn takes on e4 and a white pawn (or any
    white piece) takes back, e4 looks the same afterwards, so it must not be required
    to change, and a change there is not evidence for the candidate.
    """
    after = board.copy(stack=False)
    for move in moves:
        after.push(move)
    return {chess.square_name(sq) for sq in chess.SQUARES
            if board.color_at(sq) != after.color_at(sq)}


def _queen_or_normal(moves):
    """Legal moves, with promotions only to a queen (auto-queen, for now)."""
    return [m for m in moves if m.promotion in (None, chess.QUEEN)]


def _occupant(color: bool | None) -> int:
    """Index of a square's occupant in a SquareClass: 0 empty, 1 white, 2 black."""
    return 0 if color is None else (1 if color == chess.WHITE else 2)


@dataclass
class SequenceMatch:
    """Result of match_sequences(): which sequence of moves explains the change."""
    moves: list[chess.Move] | None   # the detected moves, or None if rejected
    confident: bool                  # False -> apply, but show a "low confidence" warning
    score: float                     # best candidate's score = -error (0 is a perfect fit)
    squares: set[str]                # best candidate's squares (even if rejected)
    reason: str                      # human-readable explanation
    runner_up: list[chess.Move] | None = None
    candidates: list[tuple[list[chess.Move], float]] = field(default_factory=list)  # top 3
    detail: str = ""                 # the top candidates with their errors, for the log
    breakdown: str = ""              # per-square reasons for the top two candidates


def noise_threshold(scores: dict[str, float]) -> float:
    """Adaptive "this square really changed" threshold, from the board's own noise.

    Most squares don't change, so the median score is the background level and the
    median absolute deviation (MAD, x1.4826 to match a standard deviation) is its
    spread; a handful of moved pieces barely affect either. The threshold is
    background + NOISE_SIGMAS spreads, but never below NOISE_LEVEL.
    """
    values = list(scores.values())
    median = statistics.median(values)
    spread = 1.4826 * statistics.median(abs(v - median) for v in values)
    return max(NOISE_LEVEL, median + NOISE_SIGMAS * spread)


def change_levels(scores: dict[str, float], threshold: float) -> dict[str, float]:
    """Turn each square's raw score into 'how much it changed', from 0 to 1.

    0 = background noise (below half the threshold), 1 = a complete change (the scale
    is FULL_CHANGE, or half the strongest change on a low-contrast board, but never
    below twice the threshold). In between = partial: a piece that was nudged, a
    shadow, or a weak piece on a same-coloured square.
    """
    floor = threshold / 2
    full = max(2 * threshold, min(FULL_CHANGE, max(scores.values()) / 2))
    return {name: min(1.0, max(0.0, (value - floor) / (full - floor)))
            for name, value in scores.items()}


def _score_candidate(board: chess.Board, sequence: list[chess.Move], levels: dict[str, float],
                     classes) -> tuple[float, set[str], set[str], dict[str, tuple[str, float]]]:
    """Error of one candidate, its must-change squares, its touched-but-same-colour
    squares, and the per-square reasons.

    `board` is the REFERENCE position; the candidate's final position is `board` plus
    all the moves of `sequence`. Per square:
      * colour changes (empty/white/black)      -> must look changed; else "missed".
      * colour stays, but a move started or ended there (e.g. a recapture on the same
        square, a pawn swapped for a knight)   -> a weak or moderate change is natural:
        no cost either way.
      * square untouched                        -> must look unchanged; else "unexplained".
      * with `classes` (SquareClass per square): the final occupant must match what the
        classifier sees, weighted by its confidence -> "occupancy".
    """
    final = board.copy(stack=False)
    touched = set()
    for move in sequence:
        final.push(move)
        touched.update((chess.square_name(move.from_square), chess.square_name(move.to_square)))
    changed = {chess.square_name(sq) for sq in chess.SQUARES
               if board.color_at(sq) != final.color_at(sq)}
    reasons: dict[str, tuple[str, float]] = {}
    for name, level in levels.items():
        if name in changed:
            cost, kind = 1.0 - level, "missed"
        elif name in touched:
            cost, kind = 0.0, ""
        else:
            cost, kind = level, "unexplained"
        if cost > 0:
            reasons[name] = (kind, cost)
    change_error = sum(cost for _, cost in reasons.values())
    occupancy_error = 0.0
    if classes is not None:
        for name, seen in classes.items():
            predicted = _occupant(final.color_at(chess.parse_square(name)))
            cost = OCCUPANCY_WEIGHT * seen.confidence * (1.0 - seen.probs[predicted])
            if cost > 0.02:
                kind, previous = "occupancy", reasons.get(name, ("", 0.0))[1]
                reasons[name] = (kind if not previous else f"{reasons[name][0]}+occupancy",
                                 previous + cost)
            occupancy_error += cost
    return change_error + occupancy_error, changed, touched - changed, reasons


def _explain(text: str, error: float, reasons: dict[str, tuple[str, float]]) -> str:
    worst = sorted(reasons.items(), key=lambda item: item[1][1], reverse=True)[:6]
    parts = ", ".join(f"{name} {kind} {cost:.2f}" for name, (kind, cost) in worst)
    return f"    {text}: error {error:.2f}" + (f" <- {parts}" if parts else "")


def match_sequences(board: chess.Board, scores: dict[str, float],
                    sequences: list[list[chess.Move]], describe, classes=None) -> SequenceMatch:
    """Find the sequence of moves (played from `board`) that best explains the scores.

    `board` is the position at the reference snapshot. Every candidate is played out in
    full on a copy and its final position is compared with it, square by square (see
    _score_candidate); the error is the sum of

      * missed:      a square that must change but didn't (1 - how much it changed),
      * unexplained: an untouched square that changed (how much),
      * occupancy:   the classifier (vision/occupancy.py) sees something else on a
                     square than the candidate's final position puts there.

    So a change the candidate cannot explain (the bot's captured pawn leaving d5 does
    not support "d4-d5") costs as much as a predicted change that didn't happen, and
    "bishop left b4" can't be mistaken for "white pawn arrived on b4".

    1. A candidate is dropped if a square it must change is below the adaptive
       threshold (noise_threshold): a piece cannot have moved without a trace.
    2. The lowest error wins. It is accepted if it is lower than the runner-up's by
       AMBIGUITY_MARGIN; otherwise it's ambiguous: rejected, both are named.
    3. Unrelated disturbance (e.g. lighting noise on h1) doesn't reject the move; it
       only lowers the confidence (see CONFIDENT_*).

    describe(sequence) gives the text used for a candidate in the messages.
    """
    threshold = noise_threshold(scores)
    levels = change_levels(scores, threshold)
    ranked = []
    for sequence in sequences:
        error, squares, swapped, reasons = _score_candidate(board, sequence, levels, classes)
        if not squares or min(scores[s] for s in squares) < threshold:
            continue  # this sequence would have changed a square that stayed the same
        ranked.append((error, sequence, squares, reasons, swapped))

    if not ranked:
        return SequenceMatch(None, False, 0.0, set(),
                             "No legal move explains the change "
                             f"(most changed: {top_changes(scores, 3)}).")

    # Equal errors (e.g. both saturated): the candidate with the stronger raw evidence first.
    ranked.sort(key=lambda entry: (round(entry[0], 6), -sum(scores[s] for s in entry[2])))
    error, sequence, squares, reasons, swapped = ranked[0]
    candidates = [(seq, -err) for err, seq, _, _, _ in ranked[:3]]
    text = describe(sequence)
    detail = "; ".join(f"{describe(seq)} error {err:.2f}" for err, seq, _, _, _ in ranked[:3])
    breakdown = "\n".join(_explain(describe(seq), err, why) for err, seq, _, why, _ in ranked[:2])

    runner_up = None
    if len(ranked) > 1:
        runner_error, runner_up, _, _, _ = ranked[1]
        if runner_error - error < AMBIGUITY_MARGIN:
            return SequenceMatch(None, False, -error, squares,
                                 f"Ambiguous: {text} (error {error:.2f}) or "
                                 f"{describe(runner_up)} (error {runner_error:.2f})?",
                                 runner_up, candidates, detail, breakdown)

    weakest_in = min(scores[s] for s in squares)
    # (a square where a piece was swapped for one of the same colour may well change)
    strongest_out = max(scores[s] for s in SQUARE_NAMES if s not in squares | swapped)
    occupancy_error = sum(cost for kind, cost in reasons.values() if "occupancy" in kind)
    confident = (weakest_in >= CONFIDENT_SQUARE_CHANGE
                 and weakest_in - strongest_out >= CONFIDENT_MARGIN
                 and occupancy_error < CONFIDENT_OCCUPANCY_ERROR)
    if confident:
        reason = f"Detected {text} (error {error:.2f})."
    else:
        reason = (f"Applied {text} (low confidence): weakest square {weakest_in:.0f}, "
                  f"strongest other square {strongest_out:.0f}"
                  + (f", occupancy mismatch {occupancy_error:.1f}." if occupancy_error else "."))
    return SequenceMatch(sequence, confident, -error, squares, reason, runner_up,
                         candidates, detail, breakdown)


@dataclass
class MoveMatch:
    """Result of match_move()."""
    move: chess.Move | None          # the move to apply, or None if rejected
    confident: bool                  # False -> apply, but show a "low confidence" warning
    score: float                     # best candidate's score = -error (0 is a perfect fit)
    squares: set[str]                # best candidate's squares (even if rejected)
    reason: str                      # human-readable explanation
    runner_up: chess.Move | None = None
    candidates: list[tuple[chess.Move, float]] = field(default_factory=list)  # top 3 (move, score)
    detail: str = ""                 # the top candidates with their errors, for the log
    breakdown: str = ""              # per-square reasons for the top two candidates


def match_move(board: chess.Board, scores: dict[str, float], classes=None) -> MoveMatch:
    """Find the single legal move that best explains the change scores.

    See match_sequences() for the rules. Promotions only to a queen (auto-queen).
    """
    sequences = [[move] for move in _queen_or_normal(board.legal_moves)]
    result = match_sequences(board, scores, sequences, lambda seq: board.san(seq[0]), classes)
    return MoveMatch(result.moves[0] if result.moves else None, result.confident,
                     result.score, result.squares, result.reason,
                     result.runner_up[0] if result.runner_up else None,
                     [(seq[0], sc) for seq, sc in result.candidates], result.detail,
                     result.breakdown)


def match_engine_then_reply(board: chess.Board, scores: dict[str, float],
                            engine_move: chess.Move, classes=None) -> SequenceMatch:
    """Stockfish's move is certain; find the human's reply to it.

    `board` is the position at the REFERENCE snapshot, i.e. before Stockfish's move.
    The human then played Stockfish's move and a reply, and pressed SPACE: pressing
    SPACE means a reply was played. The only unknown is therefore the reply, and the
    candidates are exactly the legal replies in the position after `engine_move`
    (Result.moves is [engine_move, reply]). There is no "no reply" candidate.

    The one exception: if Stockfish's move ends the game there is no reply to find,
    and SPACE just confirms that it was played (Result.moves is [engine_move]).
    """
    after = board.copy()
    after.push(engine_move)
    replies = _queen_or_normal(after.legal_moves)
    if not replies:
        return match_sequences(board, scores, [[engine_move]],
                               lambda seq: f"Stockfish's {board.san(engine_move)}", classes)
    sequences = [[engine_move, reply] for reply in replies]
    return match_sequences(board, scores, sequences, lambda seq: after.san(seq[1]), classes)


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
