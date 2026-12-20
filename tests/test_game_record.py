"""Tests for chess_logic/game_record.py. Run from the project root: python -m unittest -v"""

import tempfile
import unittest
from pathlib import Path

import chess

from chess_logic.game_record import board_at_ply, load_game, move_list_lines, ply_label, save_game


def play(*sans: str, fen: str = chess.STARTING_FEN) -> chess.Board:
    board = chess.Board(fen)
    for san in sans:
        board.push_san(san)
    return board


class TestMoveListLines(unittest.TestCase):
    def test_empty_game(self):
        self.assertEqual(move_list_lines(chess.Board()), [])

    def test_pairs_white_and_black_moves(self):
        board = play("e4", "e5", "Nf3", "Nc6", "Bb5")
        self.assertEqual(move_list_lines(board), ["1. e4 e5", "2. Nf3 Nc6", "3. Bb5"])

    def test_special_moves_notation(self):
        board = play("e4", "d5", "e5", "f5", "exf6", "Nc6", "Nf3", "e5", "Bc4", "Be6", "O-O")
        self.assertEqual(move_list_lines(board)[2], "3. exf6 Nc6")  # en passant
        self.assertEqual(move_list_lines(board)[-1], "6. O-O")

    def test_game_starting_with_black_to_move(self):
        board = play("e5", "Nf3", fen="rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
        self.assertEqual(move_list_lines(board), ["1... e5", "2. Nf3"])


class TestBoardAtPly(unittest.TestCase):
    def setUp(self):
        self.game = play("e4", "e5", "Nf3", "Nc6", "Bb5")

    def test_start_position(self):
        self.assertEqual(board_at_ply(self.game, 0).fen(), chess.STARTING_FEN)

    def test_middle_keeps_history_and_drops_later_moves(self):
        earlier = board_at_ply(self.game, 3)
        self.assertEqual(move_list_lines(earlier), ["1. e4 e5", "2. Nf3"])
        self.assertEqual(earlier.turn, chess.BLACK)
        self.assertEqual(len(self.game.move_stack), 5)  # the original game is untouched

    def test_full_game_is_a_copy(self):
        self.assertEqual(board_at_ply(self.game, 5).fen(), self.game.fen())

    def test_out_of_range_raises(self):
        with self.assertRaises(ValueError):
            board_at_ply(self.game, 6)

    def test_labels(self):
        self.assertEqual(ply_label(self.game, 0), "the start")
        self.assertEqual(ply_label(self.game, 1), "1. e4")
        self.assertEqual(ply_label(self.game, 4), "2... Nc6")


class TestSaveAndLoad(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "game.pgn"

    def tearDown(self):
        self.tmp.cleanup()

    def test_missing_file_gives_none(self):
        self.assertIsNone(load_game(self.path))

    def test_round_trip_keeps_position_and_history(self):
        board = play("e4", "d5", "exd5", "Qxd5", "Nc3", "Qa5", "d4", "c6", "Nf3", "Bg4", "Be2", "e6", "O-O")
        save_game(board, self.path)
        loaded = load_game(self.path)
        self.assertEqual(loaded.fen(), board.fen())
        self.assertEqual(loaded.move_stack, board.move_stack)

    def test_round_trip_promotion(self):
        board = play("a7a8q", fen="8/P3k3/8/8/8/8/8/4K3 w - - 0 1")
        save_game(board, self.path)
        self.assertEqual(load_game(self.path).fen(), board.fen())

    def test_invalid_file_raises(self):
        self.path.write_text("1. e4 e5 2. Ke3 Ke6 3. Qxh7\n")  # illegal moves
        # python-chess also logs the parse error; capture it to keep the test output clean.
        with self.assertRaises(ValueError), self.assertLogs("chess.pgn", level="ERROR"):
            load_game(self.path)


if __name__ == "__main__":
    unittest.main()
