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
from vision.occupancy import SquareClass, classes_from_board
from vision.move_detector import (
    NOISE_LEVEL,
    SQUARE_NAMES,
    match_engine_then_reply,
    match_move,
    noise_threshold,
    square_change_scores,
    squares_changed_by,
    squares_changed_by_moves,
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


class TestMatchEngineThenReply(unittest.TestCase):
    """One snapshot holds Stockfish's move (played by the human) and the human's reply."""

    def setUp(self):
        self.board = chess.Board()
        self.board.push_san("e4")      # the human (White) played e4
        self.engine = chess.Move.from_uci("e7e5")  # Stockfish (Black) asked for e5

    def test_engine_move_and_reply(self):
        result = match_engine_then_reply(self.board, scores_with(["e7", "e5", "g1", "f3"]), self.engine)
        self.assertEqual([m.uci() for m in result.moves], ["e7e5", "g1f3"])
        self.assertTrue(result.confident)

    def test_space_always_means_a_reply_was_played(self):
        # Only Stockfish's move changed: there is no "no reply" outcome. Nothing is applied.
        result = match_engine_then_reply(self.board, scores_with(["e7", "e5"]), self.engine)
        self.assertIsNone(result.moves)

    def test_reply_capturing_the_engine_piece(self):
        # Stockfish: Nf6; the human's queen takes it there. f6 goes from empty to the
        # white queen, so only 3 squares change: g8, f6 and f3.
        board = chess.Board()
        for san in ("e4", "e5", "Qf3"):
            board.push_san(san)
        engine = board.parse_san("Nf6")
        result = match_engine_then_reply(board, scores_with(["g8", "f6", "f3"]), engine)
        self.assertEqual([m.uci() for m in result.moves], ["g8f6", "f3f6"])

    def test_engine_move_not_played_is_rejected(self):
        # The human only played their own move (d4), not Stockfish's e5.
        result = match_engine_then_reply(self.board, scores_with(["d2", "d4"]), self.engine)
        self.assertIsNone(result.moves)

    def test_ambiguous_reply_names_both(self):
        scores = scores_with({"e7": 60.0, "e5": 60.0, "g1": 60.0, "f3": 50.0, "h3": 48.0})
        result = match_engine_then_reply(self.board, scores, self.engine)
        self.assertIsNone(result.moves)
        self.assertIn("Nf3", result.reason)
        self.assertIn("Nh3", result.reason)

class TestTwoPlyInOneSnapshot(unittest.TestCase):
    """Stockfish's move and the human's reply are resolved together against one reference."""

    def assertSequence(self, fen, engine_uci, changed, expected_ucis):
        board = chess.Board(fen)
        result = match_engine_then_reply(board, scores_with(changed), chess.Move.from_uci(engine_uci))
        self.assertIsNotNone(result.moves, result.reason)
        self.assertEqual([m.uci() for m in result.moves], expected_ucis, result.reason)
        return result

    def test_reported_failure_recapture_on_the_same_square(self):
        # Real game: 1.d4 Nf6 2.c4 c6 3.Nc3 d5 4.cxd5 cxd5 5.f3 e6 6.e4; Stockfish dxe4,
        # the human fxe4. Observed scores: d5 155, f3 47, d4 22, e4 15, the rest ~0-3.
        board = chess.Board()
        for san in "d4 Nf6 c4 c6 Nc3 d5 cxd5 cxd5 f3 e6 e4".split():
            board.push_san(san)
        engine = board.parse_san("dxe4")
        for noise in (0.0, 2.0, 3.0):  # the verdict must not hinge on the exact noise level
            with self.subTest(noise=noise):
                scores = scores_with({"d5": 155.0, "f3": 47.0, "d4": 22.0, "e4": 15.0}, noise=noise)
                result = match_engine_then_reply(board, scores, engine)
                self.assertIsNotNone(result.moves, result.reason)
                self.assertEqual([m.uci() for m in result.moves], ["d5e4", "f3e4"])
                # fxe4 beats the runner-up (d4-d5) clearly, not by a hair.
                self.assertGreater(result.candidates[0][1] - result.candidates[1][1], 1.0)

    def test_unexplained_change_counts_against_a_candidate(self):
        # Only f3 and d5 changed: the candidate "d4-d5" would also need d4 and e4 to change.
        board = chess.Board()
        for san in "d4 Nf6 c4 c6 Nc3 d5 cxd5 cxd5 f3 e6 e4".split():
            board.push_san(san)
        result = match_engine_then_reply(board, scores_with(["d5", "f3"]), board.parse_san("dxe4"))
        self.assertEqual([m.uci() for m in result.moves], ["d5e4", "f3e4"])

    def test_same_colour_replacement_looks_unchanged(self):
        # Black's bishop takes the white knight on e4, the white queen takes the bishop:
        # e4 holds a white piece before and after, so only g6 and d3 should change.
        board = chess.Board("4k3/8/6b1/8/4N3/3Q4/8/4K3 b - - 0 1")
        moves = [chess.Move.from_uci("g6e4"), chess.Move.from_uci("d3e4")]
        self.assertEqual(squares_changed_by_moves(board, moves), {"g6", "d3"})
        self.assertSequence(board.fen(), "g6e4", {"g6": 60.0, "d3": 60.0, "e4": 4.0},
                            ["g6e4", "d3e4"])

    def test_castling_after_the_engine_move(self):
        self.assertSequence("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "a8a7",
                            ["a8", "a7", "e1", "f1", "g1", "h1"], ["a8a7", "e1g1"])

    def test_engine_castles_then_human_moves(self):
        self.assertSequence("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "e8c8",
                            ["e8", "d8", "c8", "a8", "a1", "a2"], ["e8c8", "a1a2"])

    def test_en_passant_reply_to_the_engine_pawn_push(self):
        # Stockfish pushes d7-d5, the human takes en passant (e5xd6). The pawn on d5 is
        # there only in between: d5 looks the same before and after.
        result = self.assertSequence("4k3/3p4/8/4P3/8/8/8/4K3 b - - 0 1", "d7d5",
                                     ["d7", "e5", "d6"], ["d7d5", "e5d6"])
        self.assertEqual(result.squares, {"d7", "e5", "d6"})

    def test_promotion_reply_after_the_engine_move(self):
        self.assertSequence("8/P3k3/8/8/8/8/8/4K3 b - - 0 1", "e7e6",
                            ["e7", "e6", "a7", "a8"], ["e7e6", "a7a8q"])

    def test_capture_promotion_reply(self):
        self.assertSequence("1r2k3/P7/8/8/8/8/8/4K3 b - - 0 1", "e8d8",
                            ["e8", "d8", "a7", "b8"], ["e8d8", "a7b8q"])

    def test_engine_promotes_then_human_replies(self):
        self.assertSequence("8/P3k3/8/8/8/4K3/p7/8 b - - 0 1", "a2a1q",
                            ["a2", "a1", "a7", "a8"], ["a2a1q", "a7a8q"])

    def test_single_ply_still_works(self):
        # SPACE right after one move, no engine involved.
        result = match_move(chess.Board(), scores_with({"e2": 70.0, "e4": 30.0}))
        self.assertEqual(result.move.uci(), "e2e4")


class TestAdaptiveThreshold(unittest.TestCase):
    def test_quiet_board_uses_the_minimum(self):
        self.assertEqual(noise_threshold(scores_with([])), NOISE_LEVEL)

    def test_noisy_board_raises_the_threshold(self):
        scores = {name: (3.0, 5.0, 7.0, 9.0)[i % 4] for i, name in enumerate(SQUARE_NAMES)}
        scores.update({"e2": 70.0, "e4": 60.0})
        self.assertGreater(noise_threshold(scores), NOISE_LEVEL)
        self.assertEqual(match_move(chess.Board(), scores).move.uci(), "e2e4")

    def test_moved_pieces_do_not_inflate_the_threshold(self):
        self.assertEqual(noise_threshold(scores_with(["a1", "a2", "b1", "b2", "c1", "c2"])), NOISE_LEVEL)


def sans_board(sans: str) -> chess.Board:
    board = chess.Board()
    for san in sans.split():
        board.push_san(san)
    return board


def final_position(board, *moves) -> chess.Board:
    final = board.copy()
    for move in moves:
        final.push(move)
    return final


class TestReportedTwoPlyFailures(unittest.TestCase):
    """Real failures: Stockfish's move is certain, only the reply is searched, and what
    stands on each square afterwards (classifier) settles what change scores can't."""

    def resolve(self, sans, bot_san, changed, noise=2.0, use_classes=True, truth=None):
        board = sans_board(sans)
        bot = board.parse_san(bot_san)
        scores = scores_with({k: float(v) for k, v in changed.items()}, noise=noise)
        classes = None
        if use_classes:  # an ideal classifier looking at the true final position
            classes = classes_from_board(final_position(board, bot, chess.Move.from_uci(truth)))
        return board, bot, match_engine_then_reply(board, scores, bot, classes)

    def test_fxe4_recapture_on_the_same_square(self):
        sans = "d4 Nf6 c4 c6 Nc3 d5 cxd5 cxd5 f3 e6 e4"
        for noise in (0.0, 2.0, 3.0):
            with self.subTest(noise=noise):
                board, bot, result = self.resolve(sans, "dxe4", {"d5": 155, "f3": 47, "d4": 22, "e4": 15},
                                                  noise, truth="f3e4")
                self.assertEqual(result.moves, [bot, chess.Move.from_uci("f3e4")], result.reason)
                self.assertTrue(result.confident or noise > 0, result.reason)

    def test_nxd5_knight_recaptures_a_knight(self):
        sans = "d4 c6 c4 Nf6 f3 e5 dxe5 Qa5+ Nc3 Qxe5 e4 d5 f4 Qe6 e5 b5 cxd5"
        board, bot, result = self.resolve(sans, "Nxd5", {"c3": 36, "d5": 26, "f6": 24}, truth="c3d5")
        self.assertEqual(result.moves, [bot, chess.Move.from_uci("c3d5")], result.reason)
        self.assertTrue(result.confident, result.reason)  # d5 changing is natural: a swap

    def test_bxc3_not_the_pawn_push_to_an_empty_b4(self):
        sans = ("d4 Nf6 c4 d6 Nc3 e5 dxe5 dxe5 Qxd8+ Kxd8 Bg5 Be6 e3 Kc8 Nf3 Nbd7 Be2 Bb4 "
                "Rc1 Ne4 O-O")
        changed = {"b2": 105, "b4": 58, "c3": 30}
        board, bot, result = self.resolve(sans, "Bxc3", changed, truth="b2c3")
        self.assertEqual(result.moves, [bot, chess.Move.from_uci("b2c3")], result.reason)
        # Change magnitudes alone can't tell: b2-b4 is legal and explains the same squares.
        _, _, blind = self.resolve(sans, "Bxc3", changed, use_classes=False, truth="b2c3")
        self.assertIsNone(blind.moves)
        self.assertIn("b4", blind.reason)

    def test_unsure_classifier_does_not_override_the_evidence(self):
        # A classifier that is sure of the WRONG thing but with no reliability counts for nothing.
        sans = "d4 Nf6 c4 c6 Nc3 d5 cxd5 cxd5 f3 e6 e4"
        board = sans_board(sans)
        bot = board.parse_san("dxe4")
        wrong = classes_from_board(final_position(board, bot, chess.Move.from_uci("d4d5")))
        unreliable = {name: SquareClass(seen.probs, reliability=0.0) for name, seen in wrong.items()}
        scores = scores_with({"d5": 155.0, "f3": 47.0, "d4": 22.0, "e4": 15.0}, noise=2.0)
        result = match_engine_then_reply(board, scores, bot, unreliable)
        self.assertEqual(result.moves[1], chess.Move.from_uci("f3e4"))

    def test_ambiguity_logs_a_per_square_breakdown_for_both(self):
        board = chess.Board()
        board.push_san("e4")
        scores = scores_with({"e7": 60.0, "e5": 60.0, "g1": 60.0, "f3": 50.0, "h3": 48.0})
        result = match_engine_then_reply(board, scores, chess.Move.from_uci("e7e5"))
        self.assertIsNone(result.moves)
        lines = result.breakdown.splitlines()
        self.assertEqual(len(lines), 2)
        self.assertTrue(any("Nf3" in line for line in lines))
        self.assertTrue(any("Nh3" in line and "unexplained" in line for line in lines))

    def test_single_ply_from_a_loaded_position_that_already_holds_rd8(self):
        # Loaded after Stockfish's ...Rd8 (White to move): only ONE move is looked for.
        board = chess.Board("3r3r/4k3/8/8/8/8/5PPP/6K1 w - - 0 1")
        scores = scores_with({"g1": 103.0, "f1": 38.0, "h8": 0.0, "d8": 0.0}, noise=1.0)
        result = match_move(board, scores)
        self.assertEqual(board.san(result.move), "Kf1")

    def test_stockfish_move_that_ends_the_game_needs_no_reply(self):
        board = sans_board("f3 e5 g4")  # Black to move: ...Qh4 is mate
        bot = board.parse_san("Qh4#")
        result = match_engine_then_reply(board, scores_with(["d8", "h4"]), bot)
        self.assertEqual(result.moves, [bot])


class TestTwoPlyWithClassifier(unittest.TestCase):
    """Recaptures with other piece types, castling, en passant, promotion: bot move + reply."""

    def check(self, fen, bot_uci, reply_uci, changed):
        board = chess.Board(fen)
        bot, reply = chess.Move.from_uci(bot_uci), chess.Move.from_uci(reply_uci)
        classes = classes_from_board(final_position(board, bot, reply))
        result = match_engine_then_reply(board, scores_with(changed), bot, classes)
        self.assertEqual(result.moves, [bot, reply], result.reason)
        return result

    def test_recapture_with_a_different_piece_type(self):
        # ...Bxe4 Qxe4 (white knight -> black bishop -> white queen): e4 looks the same.
        # Weak (swap) change on e4 is fine.
        self.check("4k3/8/6b1/8/4N3/3Q4/8/4K3 b - - 0 1", "g6e4", "d3e4",
                   {"g6": 60.0, "d3": 60.0, "e4": 25.0})

    def test_recapture_pawn_replaced_by_a_bishop(self):
        # ...Nxe4 Bxe4: e4 holds a white pawn before and a white bishop after.
        self.check("4k3/8/3n4/8/4P3/3B4/8/4K3 b - - 0 1", "d6e4", "d3e4",
                   {"d6": 60.0, "d3": 60.0, "e4": 25.0})

    def test_castling_after_the_bot_move(self):
        self.check("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "a8a7", "e1g1",
                   ["a8", "a7", "e1", "f1", "g1", "h1"])

    def test_castling_by_the_bot_then_my_move(self):
        self.check("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "e8c8", "a1a2",
                   ["e8", "d8", "c8", "a8", "a1", "a2"])

    def test_en_passant_reply_to_a_double_push(self):
        self.check("4k3/3p4/8/4P3/8/8/8/4K3 b - - 0 1", "d7d5", "e5d6", ["d7", "e5", "d6"])

    def test_promotion_reply(self):
        self.check("8/P3k3/8/8/8/8/8/4K3 b - - 0 1", "e7e6", "a7a8q", ["e7", "e6", "a7", "a8"])

    def test_bot_promotes_then_i_promote(self):
        self.check("8/P3k3/8/8/8/4K3/p7/8 b - - 0 1", "a2a1q", "a7a8q", ["a2", "a1", "a7", "a8"])

    def test_single_ply_uses_the_classifier_too(self):
        board = chess.Board()
        move = chess.Move.from_uci("e2e4")
        result = match_move(board, scores_with(["e2", "e4"]),
                            classes_from_board(final_position(board, move)))
        self.assertEqual(result.move, move)
        self.assertTrue(result.confident)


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
