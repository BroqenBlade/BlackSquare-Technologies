"""Tests for chess_logic/engine.py. Skipped if Stockfish isn't installed.

Run from the project root: python -m unittest -v
"""

import unittest

import chess

from chess_logic.engine import ChessEngine, EngineNotFound, find_engine_path

try:
    ENGINE_PATH = find_engine_path()
except EngineNotFound:
    ENGINE_PATH = None


@unittest.skipIf(ENGINE_PATH is None, "Stockfish not installed (engines/stockfish.exe)")
class TestChessEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = ChessEngine(ENGINE_PATH, think_seconds=0.1)

    @classmethod
    def tearDownClass(cls):
        cls.engine.close()

    def test_returns_a_legal_move(self):
        board = chess.Board()
        self.assertIn(self.engine.best_move(board), board.legal_moves)

    def test_finds_mate_in_one(self):
        board = chess.Board("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")
        self.engine.set_skill(20)
        self.assertEqual(self.engine.best_move(board), chess.Move.from_uci("a1a8"))

    def test_background_thinking(self):
        board = chess.Board()
        future = self.engine.think(board)
        board.push_san("e4")  # changing our board doesn't disturb the engine's copy
        self.assertIn(future.result(timeout=10), chess.Board().legal_moves)

    def test_skill_is_clamped(self):
        self.assertEqual(self.engine.set_skill(99), 20)
        self.assertEqual(self.engine.set_skill(-5), 0)


if __name__ == "__main__":
    unittest.main()
