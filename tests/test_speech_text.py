"""Tests for chess_logic/speech_text.py. Run from the project root: python -m unittest -v"""

import unittest

import chess

from chess_logic.speech_text import game_over_speech, move_to_speech


def say(fen: str, uci: str) -> str:
    board = chess.Board(fen)
    return move_to_speech(board, chess.Move.from_uci(uci))


class TestMoveToSpeech(unittest.TestCase):
    def test_pawn_and_piece_moves(self):
        self.assertEqual(say(chess.STARTING_FEN, "e2e4"), "Pawn to E4.")
        self.assertEqual(say(chess.STARTING_FEN, "g1f3"), "Knight to F3.")

    def test_capture(self):
        board = chess.Board()
        for san in ("e4", "d5"):
            board.push_san(san)
        self.assertEqual(move_to_speech(board, board.parse_san("exd5")), "Pawn takes D5.")

    def test_castling(self):
        fen = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"
        self.assertEqual(say(fen, "e1g1"), "Castles kingside.")
        self.assertEqual(say(fen, "e1c1"), "Castles queenside.")

    def test_en_passant(self):
        self.assertEqual(say("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6"),
                         "Pawn takes D6, en passant.")

    def test_promotion_with_check(self):
        self.assertEqual(say("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8q"),
                         "Pawn to A8, promotes to queen, check.")

    def test_checkmate(self):
        board = chess.Board()
        for san in ("f3", "e5", "g4"):
            board.push_san(san)
        self.assertEqual(move_to_speech(board, board.parse_san("Qh4#")), "Queen to H4, checkmate.")

    def test_ambiguous_piece_says_where_it_comes_from(self):
        # Knights on b1 and f3 can both reach d2.
        board = chess.Board("4k3/8/8/8/8/5N2/8/1N2K3 w - - 0 1")
        self.assertEqual(move_to_speech(board, chess.Move.from_uci("b1d2")), "Knight from B1 to D2.")

    def test_game_over(self):
        board = chess.Board()
        self.assertIsNone(game_over_speech(board))
        for san in ("f3", "e5", "g4", "Qh4#"):
            board.push_san(san)
        self.assertEqual(game_over_speech(board), "Checkmate. Black wins.")
        self.assertEqual(game_over_speech(chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")),
                         "Draw by stalemate.")


if __name__ == "__main__":
    unittest.main()
