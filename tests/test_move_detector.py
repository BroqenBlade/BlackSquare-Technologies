"""Tests for vision/move_detector.py. Run from the project root:

    python -m unittest -v

No camera needed: the matching tests use hand-made change scores, and the image
tests use synthetic top-down board images.
"""

import unittest

import chess
import cv2
import numpy as np

from vision.board_view import BOARD_PX, square_center
from vision.move_detector import (
    NOISE_LEVEL,
    SQUARE_NAMES,
    match_move,
    square_change_scores,
    squares_changed_by,
)

NOISE = 3.0     # typical score of an unchanged square
CHANGED = 60.0  # typical score of a square where a piece appeared or left


def scores_with(changed: dict[str, float] | list[str], noise: float = NOISE) -> dict[str, float]:
    """64 scores at noise level, with the given squares raised."""
    scores = {name: noise for name in SQUARE_NAMES}
    if isinstance(changed, list):
        changed = {name: CHANGED for name in changed}
    scores.update(changed)
    return scores


class TestSquaresChangedBy(unittest.TestCase):
    def test_normal_move_changes_two_squares(self):
        board = chess.Board()
        self.assertEqual(squares_changed_by(board, chess.Move.from_uci("e2e4")), {"e2", "e4"})

    def test_castling_changes_four_squares(self):
        board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
        self.assertEqual(squares_changed_by(board, chess.Move.from_uci("e1g1")),
                         {"e1", "f1", "g1", "h1"})
        self.assertEqual(squares_changed_by(board, chess.Move.from_uci("e1c1")),
                         {"a1", "c1", "d1", "e1"})

    def test_en_passant_changes_three_squares(self):
        board = chess.Board("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1")
        self.assertEqual(squares_changed_by(board, chess.Move.from_uci("e5d6")),
                         {"e5", "d6", "d5"})


class TestMatchMove(unittest.TestCase):
    def assertDetects(self, board, changed, expected_uci):
        result = match_move(board, scores_with(changed))
        self.assertIsNotNone(result.move, result.reason)
        self.assertEqual(result.move.uci(), expected_uci, result.reason)

    def test_pawn_move_from_start(self):
        self.assertDetects(chess.Board(), ["e2", "e4"], "e2e4")

    def test_knight_move(self):
        self.assertDetects(chess.Board(), ["g1", "f3"], "g1f3")

    def test_capture(self):
        board = chess.Board()
        for uci in ("e2e4", "d7d5"):
            board.push_uci(uci)
        self.assertDetects(board, ["e4", "d5"], "e4d5")

    def test_black_move(self):
        board = chess.Board()
        board.push_uci("e2e4")
        self.assertDetects(board, ["c7", "c5"], "c7c5")

    def test_kingside_castling(self):
        board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
        self.assertDetects(board, ["e1", "f1", "g1", "h1"], "e1g1")

    def test_queenside_castling(self):
        board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1")
        self.assertDetects(board, ["a8", "c8", "d8", "e8"], "e8c8")

    def test_rook_move_is_not_mistaken_for_castling(self):
        # Rh1-f1 shares 2 squares with O-O; the king squares did not change.
        board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
        self.assertDetects(board, ["h1", "f1"], "h1f1")

    def test_en_passant(self):
        board = chess.Board("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1")
        self.assertDetects(board, ["e5", "d6", "d5"], "e5d6")

    def test_promotion_auto_queens(self):
        board = chess.Board("8/P3k3/8/8/8/8/8/4K3 w - - 0 1")
        result = match_move(board, scores_with(["a7", "a8"]))
        self.assertEqual(result.move, chess.Move.from_uci("a7a8q"))

    def test_capture_promotion_auto_queens(self):
        board = chess.Board("1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1")
        result = match_move(board, scores_with(["a7", "b8"]))
        self.assertEqual(result.move, chess.Move.from_uci("a7b8q"))

    def test_uneven_scores_still_match(self):
        # Real squares don't change by the same amount (e.g. a dark piece on a dark square).
        self.assertDetects(chess.Board(), {"e2": 90.0, "e4": 28.0}, "e2e4")
        self.assertTrue(match_move(chess.Board(), scores_with({"e2": 90.0, "e4": 28.0})).confident)

    def test_rook_move_with_slight_noise_on_king_squares(self):
        board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
        self.assertDetects(board, {"h1": 60.0, "f1": 60.0, "e1": 8.0, "g1": 8.0}, "h1f1")

    def test_nothing_changed_gives_no_move(self):
        result = match_move(chess.Board(), scores_with([]))
        self.assertIsNone(result.move)
        self.assertIn("No legal move", result.reason)

    def test_removed_piece_gives_no_move(self):
        # A piece was taken off the board: its square changed, no destination did.
        result = match_move(chess.Board(), scores_with(["g1"]))
        self.assertIsNone(result.move)

    def test_real_bxa3_with_lighting_noise_is_applied_with_low_confidence(self):
        # From a real test game: Black's bishop f8 takes the white bishop on a3.
        # a3 changed a lot, f8 less, and h1 showed lighting noise.
        board = chess.Board()
        for san in "Nf3 d5 d4 Bf5 g3 Nf6 Bg2 e6 O-O b5 e3 b4 a4 bxa3 b3 Nc6 Bxa3".split():
            board.push_san(san)
        scores = scores_with({"a3": 107.0, "f8": 24.0, "h1": 15.0}, noise=2.0)
        result = match_move(board, scores)
        self.assertEqual(board.san(result.move), "Bxa3")
        self.assertFalse(result.confident)
        self.assertIn("low confidence", result.reason)

    def test_small_unrelated_noise_keeps_confidence(self):
        result = match_move(chess.Board(), scores_with({"e2": 60.0, "e4": 60.0, "h1": 15.0}))
        self.assertEqual(result.move.uci(), "e2e4")
        self.assertTrue(result.confident)

    def test_two_close_candidates_are_rejected_and_both_named(self):
        # Knight left g1; f3 and h3 both changed about as much.
        result = match_move(chess.Board(), scores_with({"g1": 60.0, "f3": 50.0, "h3": 48.0}))
        self.assertIsNone(result.move)
        self.assertIn("Nf3", result.reason)
        self.assertIn("Nh3", result.reason)
        self.assertEqual(result.runner_up.uci(), "g1h3")

    def test_illegal_change_gives_no_move(self):
        # e2 -> e5 is not a legal move: e2e4 or e2e3 only half-match.
        result = match_move(chess.Board(), scores_with(["e2", "e5"]))
        self.assertIsNone(result.move)

    def test_extra_disturbed_square_applies_move_with_low_confidence(self):
        # The move happened, but another square changed as much (a knocked piece?):
        # apply the only move that fits, but flag it.
        result = match_move(chess.Board(), scores_with(["e2", "e4", "d1"]))
        self.assertEqual(result.move.uci(), "e2e4")
        self.assertFalse(result.confident)


def synthetic_board(occupied: set[str], brightness: int = 0) -> np.ndarray:
    """A top-down 800x800 board image with a dark disc on each occupied square."""
    img = np.zeros((BOARD_PX, BOARD_PX, 3), np.uint8)
    for name in SQUARE_NAMES:
        file_index, rank_index = "abcdefgh".index(name[0]), int(name[1]) - 1
        light = (file_index + rank_index) % 2 == 1
        cx, cy = square_center(name)
        img[cy - 50:cy + 50, cx - 50:cx + 50] = 190 if light else 90
    for name in occupied:
        cv2.circle(img, square_center(name), 30, (40, 30, 200), -1)
    return cv2.add(img, np.full_like(img, brightness)) if brightness else img


START = {f + r for f in "abcdefgh" for r in "1278"}


class TestChangeScoresOnImages(unittest.TestCase):
    def test_moved_piece_scores_highest(self):
        before = synthetic_board(START)
        after = synthetic_board(START - {"e2"} | {"e4"})
        scores = square_change_scores(before, after)
        top_two = sorted(scores, key=scores.get, reverse=True)[:2]
        self.assertEqual(set(top_two), {"e2", "e4"})
        self.assertEqual(match_move(chess.Board(), scores).move.uci(), "e2e4")

    def test_lighting_gradient_is_corrected(self):
        # The light gets up to 30% brighter towards the h-file (a multiplicative change,
        # stronger on light squares): no square outside the move should look changed.
        before = synthetic_board(START)
        after = synthetic_board(START - {"b1"} | {"c3"}).astype(np.float32)
        after *= np.linspace(1.0, 1.3, BOARD_PX, dtype=np.float32)[None, :, None]
        scores = square_change_scores(before, np.clip(after, 0, 255))
        unrelated = max(v for k, v in scores.items() if k not in ("b1", "c3"))
        self.assertLess(unrelated, NOISE_LEVEL)
        result = match_move(chess.Board(), scores)
        self.assertEqual(result.move.uci(), "b1c3")
        self.assertTrue(result.confident)

    def test_global_lighting_change_is_ignored(self):
        before = synthetic_board(START)
        after = synthetic_board(START - {"g1"} | {"f3"}, brightness=25)
        scores = square_change_scores(before, after)
        self.assertLess(scores["a1"], 1.0)  # the brightness shift is removed by the median
        self.assertEqual(match_move(chess.Board(), scores).move.uci(), "g1f3")


if __name__ == "__main__":
    unittest.main()
