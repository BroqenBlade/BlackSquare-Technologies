"""What is on each square: empty, a white piece or a black piece (see DECISIONS.md, D5).

The change score (move_detector.square_change_scores) says HOW MUCH a square changed,
not WHAT is there now: "bishop left b4" and "a white pawn arrived on b4" are both a big
change. This module looks at the square itself.

How it works, with nothing to configure by hand:
  * Learning. Whenever the position on the board is known for sure (the reference
    snapshot after setup, and after every confidently detected move), we know which
    squares are empty and which hold white or black pieces. From that snapshot we keep
      - for every square known to be empty: its mean colour (an "empty appearance"),
      - the mean colour of white pieces and of black pieces, and how much it varies.
    An empty square that is occupied now keeps its older appearance, refreshed the
    next time that square is seen empty. Until then it falls back to the average of
    known empty squares of the same shade, trusted less.
  * Classifying. The new snapshot is corrected for lighting like the change scores
    (relative to the reference snapshot), then each square's mean colour is compared
    with its three prototypes (empty / white / black). The distances become
    probabilities (a Gaussian per class), and `confidence` says how far the best class
    is ahead of the second and how trustworthy the prototypes are.

Only NumPy/OpenCV/python-chess: the matching code in move_detector.py just receives the
resulting {square name: SquareClass}, so it can be tested without images.
"""

from dataclasses import dataclass

import chess
import cv2
import numpy as np

from vision.move_detector import SQUARE_NAMES, _CIRCLE_MASKS, local_lighting_gain

EMPTY, WHITE, BLACK = 0, 1, 2
CLASS_NAMES = ("empty", "white", "black")

SIGMA_MIN = 8.0             # smallest colour spread (0-255 scale) of any class
SCATTER_FACTOR = 1.5        # a piece class's spread = this x how much its known pieces vary
MIN_SEPARATION = 25.0       # white and black prototypes closer than this: colours unreliable
FALLBACK_RELIABILITY = 0.6  # trust in a square whose own empty appearance is unknown


@dataclass(frozen=True)
class SquareClass:
    """The classifier's verdict for one square."""
    probs: tuple[float, float, float]   # P(empty), P(white), P(black); sums to 1
    reliability: float = 1.0            # 0..1: how much the prototypes can be trusted

    @property
    def label(self) -> int:
        return int(np.argmax(self.probs))

    @property
    def name(self) -> str:
        return CLASS_NAMES[self.label]

    @property
    def confidence(self) -> float:
        """Margin between the best and the second-best class, times reliability (0..1).

        Used as the weight of this square in the move scoring: an unsure square
        (probabilities spread out) or untrustworthy prototypes count for little.
        """
        best, second = sorted(self.probs, reverse=True)[:2]
        return (best - second) * self.reliability

    @staticmethod
    def certain(occupant: int, reliability: float = 1.0) -> "SquareClass":
        probs = [0.0, 0.0, 0.0]
        probs[occupant] = 1.0
        return SquareClass(tuple(probs), reliability)


def occupant_of(board: chess.Board, square: int) -> int:
    color = board.color_at(square)
    return EMPTY if color is None else (WHITE if color == chess.WHITE else BLACK)


def classes_from_board(board: chess.Board) -> dict[str, SquareClass]:
    """A perfect classifier output for `board` (for tests and for what-if checks)."""
    return {chess.square_name(sq): SquareClass.certain(occupant_of(board, sq))
            for sq in chess.SQUARES}


# ------------------------------------------------------------------------------ image side

def square_colors(img: np.ndarray) -> np.ndarray:
    """Mean colour (B, G, R) of each square's centre circle: array (64, 3), python-chess
    square order. A light blur first, as in the change scores."""
    img = cv2.GaussianBlur(img.astype(np.float32), (5, 5), 0)
    colors = np.zeros((64, 3))
    for name, (rows, cols, circle) in _CIRCLE_MASKS.items():
        colors[chess.parse_square(name)] = img[rows, cols][circle].mean(axis=0)
    return colors


def _shade(square: int) -> int:
    return (chess.square_file(square) + chess.square_rank(square)) % 2


@dataclass
class _Prototype:
    color: np.ndarray    # mean colour (3,)
    level: float         # the model's lighting level when it was learned (OccupancyModel.light)
    scatter: float = 0.0  # how much the samples varied around the mean


class OccupancyModel:
    """What empty squares, white pieces and black pieces look like on this board."""

    def __init__(self):
        self.empty: dict[int, _Prototype] = {}
        self.white: _Prototype | None = None
        self.black: _Prototype | None = None
        # Lighting. Snapshots are taken at different moments, so prototypes learned
        # earlier are rescaled to the current light. The light is NOT measured as the
        # board's average brightness (that depends on where the pieces are): it is the
        # median, over all squares, of how much brighter each is than in the last
        # learned snapshot. Few squares change between two snapshots, and the median
        # ignores them. `light` is relative to the first snapshot learned (= 1.0).
        self.light = 1.0
        self._last_lum: np.ndarray | None = None

    def relative_light(self, lum: np.ndarray) -> float:
        """The lighting level of a snapshot with per-square brightness `lum` (64,)."""
        if self._last_lum is None:
            return 1.0
        return self.light * float(np.median((lum + 1.0) / (self._last_lum + 1.0)))

    def learn(self, snapshot: np.ndarray, board: chess.Board) -> None:
        """Learn from a snapshot whose position (`board`) is known for sure."""
        colors = square_colors(snapshot)
        lum = colors.mean(axis=1)
        level = self.light = self.relative_light(lum)
        self._last_lum = lum
        samples = {WHITE: [], BLACK: []}
        for square in chess.SQUARES:
            occupant = occupant_of(board, square)
            if occupant == EMPTY:
                self.empty[square] = _Prototype(colors[square].copy(), level)
            else:
                samples[occupant].append(colors[square])
        for occupant, attribute in ((WHITE, "white"), (BLACK, "black")):
            if samples[occupant]:
                mean = np.mean(samples[occupant], axis=0)
                scatter = float(np.sqrt(np.mean(np.sum((np.array(samples[occupant]) - mean) ** 2,
                                                       axis=1))))
                setattr(self, attribute, _Prototype(mean, level, scatter))

    @property
    def ready(self) -> bool:
        return self.white is not None and self.black is not None and bool(self.empty)

    def _empty_color(self, square: int, level: float) -> tuple[np.ndarray, float]:
        """The square's empty appearance (scaled to `level`) and how much to trust it."""
        own = self.empty.get(square)
        if own is not None:
            return own.color * level / own.level, 1.0
        same_shade = [p.color * level / p.level for sq, p in self.empty.items()
                      if _shade(sq) == _shade(square)]
        if not same_shade:
            same_shade = [p.color * level / p.level for p in self.empty.values()]
        return np.mean(same_shade, axis=0), FALLBACK_RELIABILITY


def classify_squares(model: OccupancyModel, reference: np.ndarray,
                     snapshot: np.ndarray) -> dict[str, SquareClass] | None:
    """Classify every square of `snapshot`. None if the model has learned nothing yet.

    `reference` is the snapshot the move is detected against: the lighting change
    between it and `snapshot` is estimated (local_lighting_gain) and removed, so a
    shadow or a brightness drift doesn't turn an empty square into a "piece".
    """
    if not model.ready:
        return None
    ref_colors, now_colors = square_colors(reference), square_colors(snapshot)
    ref_lum, now_lum = ref_colors.mean(axis=1), now_colors.mean(axis=1)
    gain = local_lighting_gain(ref_lum.reshape(8, 8), now_lum.reshape(8, 8))
    level = model.relative_light(ref_lum)  # prototypes are scaled to the reference's lighting

    white = model.white.color * level / model.white.level
    black = model.black.color * level / model.black.level
    separation = float(np.linalg.norm(white - black))
    color_trust = min(1.0, separation / MIN_SEPARATION)
    sigma = {
        WHITE: max(SIGMA_MIN, SCATTER_FACTOR * model.white.scatter),
        BLACK: max(SIGMA_MIN, SCATTER_FACTOR * model.black.scatter),
        EMPTY: SIGMA_MIN,
    }

    result = {}
    for square in chess.SQUARES:
        observed = now_colors[square] / gain[chess.square_rank(square), chess.square_file(square)]
        empty, trust = model._empty_color(square, level)
        prototypes = {EMPTY: empty, WHITE: white, BLACK: black}
        logits = np.array([-0.5 * (np.linalg.norm(observed - prototypes[c]) / sigma[c]) ** 2
                           - np.log(sigma[c]) for c in (EMPTY, WHITE, BLACK)])
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        result[chess.square_name(square)] = SquareClass(tuple(float(p) for p in probs),
                                                        trust * color_trust)
    return result


def describe_classes(classes: dict[str, SquareClass], board: chess.Board) -> str:
    """Squares where the classifier disagrees with `board`, for the log ('' if none)."""
    wrong = []
    for name, seen in classes.items():
        expected = occupant_of(board, chess.parse_square(name))
        if seen.label != expected and seen.confidence > 0.2:
            wrong.append(f"{name}: sees {seen.name} ({seen.confidence:.2f}), "
                         f"board has {CLASS_NAMES[expected]}")
    return "; ".join(wrong)
