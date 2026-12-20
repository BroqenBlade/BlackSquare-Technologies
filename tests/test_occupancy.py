"""Tests for vision/occupancy.py (the empty / white / black classifier) and for how the
move matching uses it, on synthetic images. Run from the project root:
    python -m unittest -v
"""

import unittest

import chess
import numpy as np

from tests.synthetic import render_position
from vision.board_view import BOARD_PX
from vision.move_detector import match_engine_then_reply, match_move, square_change_scores
from vision.occupancy import (
    BLACK,
    EMPTY,
    WHITE,
    OccupancyModel,
    SquareClass,
    classes_from_board,
    classify_squares,
    describe_classes,
    occupant_of,
)


def wrong_squares(board, classes):
    return [name for name, seen in classes.items()
            if seen.label != occupant_of(board, chess.parse_square(name))]


class TestSquareClass(unittest.TestCase):
    def test_confidence_is_the_margin_times_reliability(self):
        self.assertAlmostEqual(SquareClass((0.9, 0.05, 0.05)).confidence, 0.85)
        self.assertAlmostEqual(SquareClass((0.9, 0.05, 0.05), reliability=0.5).confidence, 0.425)
        self.assertAlmostEqual(SquareClass((0.4, 0.35, 0.25)).confidence, 0.05)

    def test_certain(self):
        seen = SquareClass.certain(BLACK)
        self.assertEqual((seen.label, seen.name, seen.confidence), (BLACK, "black", 1.0))


class TestClassifier(unittest.TestCase):
    def setUp(self):
        self.start = chess.Board()
        self.reference = render_position(self.start)
        self.model = OccupancyModel()
        self.model.learn(self.reference, self.start)

    def test_unlearned_model_gives_nothing(self):
        self.assertIsNone(classify_squares(OccupancyModel(), self.reference, self.reference))

    def test_classifies_the_learned_position(self):
        classes = classify_squares(self.model, self.reference, self.reference)
        self.assertEqual(wrong_squares(self.start, classes), [])
        self.assertTrue(all(c.confidence > 0.5 for c in classes.values()))

    def test_sees_a_move_including_a_square_never_seen_empty(self):
        # e2 was never empty while learning: its appearance comes from the same-shade
        # squares, with lower reliability. e4 is a white piece, e2 now empty.
        after = chess.Board()
        after.push_san("e4")
        classes = classify_squares(self.model, self.reference, render_position(after))
        self.assertEqual(wrong_squares(after, classes), [])
        self.assertEqual(classes["e4"].name, "white")
        self.assertEqual(classes["e2"].name, "empty")
        self.assertLess(classes["e2"].reliability, classes["e4"].reliability + 1e-9)
        self.assertLess(classes["e2"].reliability, 1.0)

    def test_distinguishes_white_from_black_on_the_same_square(self):
        # A black knight takes on f3: f3 goes from a white piece to a black one.
        before = chess.Board("4k3/8/8/4n3/8/5P2/8/4K3 b - - 0 1")
        model = OccupancyModel()
        model.learn(render_position(before), before)
        after = before.copy()
        after.push_san("Nxf3")
        classes = classify_squares(model, render_position(before), render_position(after))
        self.assertEqual(wrong_squares(after, classes), [])
        self.assertEqual(classes["f3"].name, "black")

    def test_learns_empty_squares_from_later_snapshots(self):
        after = chess.Board()
        after.push_san("e4")
        self.model.learn(render_position(after), after)
        # e2 has now been seen empty: full reliability.
        classes = classify_squares(self.model, render_position(after), render_position(after))
        self.assertEqual(classes["e2"].reliability, 1.0)

    def test_lighting_drift_does_not_create_pieces(self):
        # The light gets 15% brighter towards the h-file and 5% overall.
        after = chess.Board()
        after.push_san("e4")
        image = render_position(after, brightness=1.05)
        image *= np.linspace(1.0, 1.15, BOARD_PX, dtype=np.float32)[None, :, None]
        classes = classify_squares(self.model, self.reference, np.clip(image, 0, 255))
        self.assertEqual(wrong_squares(after, classes), [])

    def test_reference_with_other_pieces_than_the_learned_position(self):
        # Regression: lighting was once measured as the board's average brightness, which
        # depends on where the pieces are. Learned at the start, used a few moves later,
        # in a slightly brighter room: nothing may be misread.
        later = chess.Board()
        for san in ("e4", "e5", "Nf3", "Nc6"):
            later.push_san(san)
        reference = render_position(later, brightness=1.08)
        after = later.copy()
        after.push_san("Bb5")
        classes = classify_squares(self.model, reference, render_position(after, brightness=1.08))
        self.assertEqual(wrong_squares(after, classes), [])

    def test_describe_classes_lists_disagreements(self):
        board = chess.Board()
        classes = classes_from_board(board)
        self.assertEqual(describe_classes(classes, board), "")
        board.push_san("e4")
        self.assertIn("e4: sees empty", describe_classes(classes, board))


class TestMatchingWithImages(unittest.TestCase):
    """The full chain on synthetic images: snapshots -> scores + classes -> move."""

    def run_two_ply(self, fen, bot_san, reply_san):
        before = chess.Board(fen)
        model = OccupancyModel()
        reference = render_position(before)
        model.learn(reference, before)
        bot = before.parse_san(bot_san)
        final = before.copy()
        final.push(bot)
        reply = final.parse_san(reply_san)
        final.push(reply)
        snapshot = render_position(final)
        scores = square_change_scores(reference, snapshot)
        classes = classify_squares(model, reference, snapshot)
        return match_engine_then_reply(before, scores, bot, classes), bot, reply

    def test_bishop_taken_and_retaken_not_confused_with_pawn_push(self):
        # The reported b4 / bxc3 situation: after ...Bxc3, b2-b4 is legal but b4 is EMPTY.
        result, bot, reply = self.run_two_ply("4k3/8/8/8/1b6/2N5/1P6/4K3 b - - 0 1", "Bxc3", "bxc3")
        self.assertEqual(result.moves, [bot, reply], result.reason)

    def test_recapture_on_the_same_square(self):
        before = "rnbqkb1r/pp3ppp/4pn2/3p4/3PP3/2N2P2/PP4PP/R1BQKBNR b KQkq - 0 6"
        result, bot, reply = self.run_two_ply(before, "dxe4", "fxe4")
        self.assertEqual(result.moves, [bot, reply], result.reason)

    def test_one_snapshot_without_a_reply_is_rejected(self):
        # SPACE means a reply was played. The picture only shows Stockfish's move, so no
        # reply can fit: nothing is applied.
        before = chess.Board("4k3/8/8/8/1b6/2N5/1P6/4K3 b - - 0 1")
        model = OccupancyModel()
        reference = render_position(before)
        model.learn(reference, before)
        final = before.copy()
        final.push_san("Bxc3")
        snapshot = render_position(final)
        result = match_engine_then_reply(before, square_change_scores(reference, snapshot),
                                         before.parse_san("Bxc3"),
                                         classify_squares(model, reference, snapshot))
        self.assertIsNone(result.moves)

    def test_single_ply_with_classes(self):
        board = chess.Board()
        model = OccupancyModel()
        reference = render_position(board)
        model.learn(reference, board)
        after = board.copy()
        after.push_san("Nf3")
        snapshot = render_position(after)
        result = match_move(board, square_change_scores(reference, snapshot),
                            classify_squares(model, reference, snapshot))
        self.assertEqual(result.move.uci(), "g1f3")
        self.assertTrue(result.confident)


if __name__ == "__main__":
    unittest.main()
