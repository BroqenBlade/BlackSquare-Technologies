"""Tests for chess_logic/game_record.py. Run from the project root: python -m unittest -v"""

import io
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import chess
import chess.pgn

from chess_logic.game_record import (
    board_at_ply,
    board_from_fen,
    game_to_pgn,
    load_game,
    move_list_lines,
    ply_label,
    save_game,
    save_pgn,
)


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


class TestBoardFromFen(unittest.TestCase):
    MIDDLEGAME = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"

    def test_valid_fen_round_trips(self):
        board = board_from_fen(self.MIDDLEGAME)
        self.assertEqual(board.fen(), self.MIDDLEGAME)
        self.assertEqual(board.move_stack, [])
        self.assertEqual(board.fullmove_number, 4)

    def test_copied_text_is_cleaned_up(self):
        for text in (f"  {self.MIDDLEGAME}\r\n", f'"{self.MIDDLEGAME}"', f"FEN: {self.MIDDLEGAME}",
                     self.MIDDLEGAME.replace(" ", "  ")):
            with self.subTest(text=text):
                self.assertEqual(board_from_fen(text).fen(), self.MIDDLEGAME)

    def test_piece_placement_alone_means_white_to_move(self):
        board = board_from_fen("4k3/8/8/8/8/8/8/4K3")
        self.assertEqual(board.fen(), "4k3/8/8/8/8/8/8/4K3 w - - 0 1")

    def test_black_to_move_and_en_passant_are_kept(self):
        fen = "rnbqkbnr/ppp1pppp/8/8/3pP3/5N2/PPPP1PPP/RNBQKB1R b KQkq e3 0 3"
        self.assertEqual(board_from_fen(fen).fen(), fen)

    def test_castling_rights_without_a_rook_are_dropped(self):
        board = board_from_fen("4k3/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
        self.assertEqual(board.fen(), "4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1")

    def test_garbage_is_rejected(self):
        for text in ("", "   ", "hello", "e4 e5 Nf3", "8/8/8/8/8/8/8 w - - 0 1"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                board_from_fen(text)

    def test_impossible_positions_are_rejected_with_a_reason(self):
        cases = {
            "8/8/8/8/8/8/8/4K3 w - - 0 1": "no black king",
            "4k3/8/8/8/8/8/8/4K2P w - - 0 1": "pawns on backrank",
            "4k3/8/8/8/8/8/4q3/4K3 b - - 0 1": "opposite check",
        }
        for fen, reason in cases.items():
            with self.subTest(fen=fen):
                with self.assertRaises(ValueError) as caught:
                    board_from_fen(fen)
                self.assertIn(reason, str(caught.exception))

    def test_game_continues_and_saves_from_the_custom_position(self):
        board = board_from_fen(self.MIDDLEGAME)
        board.push_san("Ng5")
        self.assertEqual(move_list_lines(board), ["4. Ng5"])
        self.assertEqual(board_at_ply(board, 0).fen(), self.MIDDLEGAME)  # "start" = the FEN
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "game.pgn"
            save_game(board, path)
            self.assertEqual(load_game(path).fen(), board.fen())
            self.assertEqual(load_game(path).root().fen(), self.MIDDLEGAME)


class TestSavePgn(unittest.TestCase):
    WHEN = datetime(2026, 12, 20, 15, 30, 12)

    def read_back(self, text: str) -> chess.pgn.Game:
        return chess.pgn.read_game(io.StringIO(text))

    def test_full_game_with_players_date_and_every_move(self):
        board = play("e4", "e5", "Nf3", "Nc6", "Bb5", "a6")
        game = self.read_back(game_to_pgn(board, "Player", "Stockfish (level 10)", self.WHEN))
        self.assertEqual(game.headers["White"], "Player")
        self.assertEqual(game.headers["Black"], "Stockfish (level 10)")
        self.assertEqual(game.headers["Date"], "2026.12.20")
        self.assertEqual(game.headers["Result"], "*")                     # not over yet
        self.assertEqual([m.uci() for m in game.mainline_moves()], [m.uci() for m in board.move_stack])
        self.assertNotIn("FEN", game.headers)                             # standard start

    def test_finished_game_has_its_result(self):
        board = play("f3", "e5", "g4", "Qh4#")
        game = self.read_back(game_to_pgn(board, "Player", "Player", self.WHEN))
        self.assertEqual(game.headers["Result"], "0-1")
        self.assertIn("Qh4# 0-1", game_to_pgn(board))

    def test_custom_start_position_is_recorded(self):
        fen = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"
        board = board_from_fen(fen)
        board.push_san("d3")
        game = self.read_back(game_to_pgn(board, "Player", "Player", self.WHEN))
        self.assertEqual((game.headers["FEN"], game.headers["SetUp"]), (fen, "1"))
        replay = game.board()
        for move in game.mainline_moves():
            replay.push(move)
        self.assertEqual(replay.fen(), board.fen())

    def test_saved_as_a_new_file_each_time(self):
        board = play("e4", "e5")
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder) / "games"          # created if missing
            first = save_pgn(board, "Player", "Player", folder, self.WHEN)
            second = save_pgn(board, "Player", "Player", folder, self.WHEN)   # same second
            later = save_pgn(board, "Player", "Player", folder, datetime(2026, 12, 20, 16, 0, 0))
            self.assertEqual(first.name, "game_2026-12-20_153012.pgn")
            self.assertEqual(second.name, "game_2026-12-20_153012_2.pgn")
            self.assertEqual(later.name, "game_2026-12-20_160000.pgn")
            self.assertEqual(len(list(folder.glob("*.pgn"))), 3)
            self.assertEqual(load_game(first).fen(), board.fen())    # readable by our own loader


if __name__ == "__main__":
    unittest.main()
