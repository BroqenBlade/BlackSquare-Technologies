"""The game loop end to end, without a camera or a real engine (main.ChessBotApp).

Camera snapshots are synthetic images of the position "on the table", Stockfish is a
fake that answers with prepared moves. Run from the project root: python -m unittest -v
"""

import contextlib
import io
import unittest
from concurrent.futures import Future
from unittest import mock

import chess
import numpy as np

import main
from chess_logic.game_record import move_list_lines
from tests.synthetic import render_position
from ui.game_panel import draw_panel


class FakeEngine:
    skill = 10

    def __init__(self, sans):
        self.sans = list(sans)

    def think(self, board):
        future = Future()
        future.set_result(board.parse_san(self.sans.pop(0)))
        return future


class FakeVoice:
    def __init__(self):
        self.said = []

    def say(self, text):
        self.said.append(text)


def table(*sans: str) -> chess.Board:
    """The position on the physical board after these moves from the start."""
    board = chess.Board()
    for san in sans:
        board.push_san(san)
    return board


class FlowCase(unittest.TestCase):
    """A ChessBotApp with a fake camera, engine and voice. Subclasses set engine_sans."""
    engine_sans = ["e5", "Nc6", "a6"]

    def setUp(self):
        self.image = render_position(chess.Board())
        patches = [mock.patch.object(main, "take_snapshot", lambda cap, matrix: self.image),
                   mock.patch.object(main, "save_game", lambda board: None)]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        corners = np.float32([[100, 100], [700, 100], [700, 700], [100, 700]])
        self.voice = FakeVoice()
        self.app = main.ChessBotApp(None, 0, corners, FakeEngine(self.engine_sans), self.voice)
        self.app.clock_press()  # takes the reference (starting position)

    def see(self, board: chess.Board):
        """The camera now sees this position; SPACE is pressed."""
        self.image = render_position(board)
        self.app.clock_press()

    def show(self, board: chess.Board):
        """The table now shows this position (nothing pressed)."""
        self.image = render_position(board)

    def moves(self) -> list[str]:
        return move_list_lines(self.app.board)

    def play_first_exchange(self):
        self.see(table("e4"))            # my e4
        self.app._poll_engine()          # Stockfish answers ...e5


class TestGameFlow(FlowCase):
    def test_stockfish_move_is_on_the_board_and_move_list_when_announced(self):
        self.play_first_exchange()
        self.assertEqual(self.moves(), ["1. e4 e5"])               # already in the record
        self.assertEqual(self.app.engine_move, chess.Move.from_uci("e7e5"))
        self.assertEqual(self.app.board.piece_at(chess.E5), chess.Piece(chess.PAWN, chess.BLACK))
        self.assertTrue(self.voice.said)                           # and announced aloud
        _, tokens = draw_panel(self.app.board, self.app.status, [])
        self.assertEqual([t.ply for t in tokens], [1, 2])          # clickable in the move list
        # The reference is still the position BEFORE it: the table hasn't seen ...e5.
        self.assertEqual(self.app.reference_board().fen(), table("e4").fen())

    def test_reply_is_detected_and_stockfish_move_not_added_twice(self):
        self.play_first_exchange()
        self.see(table("e4", "e5", "Nf3"))   # I played ...e5 for Stockfish, then Nf3
        self.assertEqual(self.moves(), ["1. e4 e5", "2. Nf3"])
        self.assertIsNone(self.app.engine_move)
        self.app._poll_engine()              # Stockfish: ...Nc6
        self.assertEqual(self.moves(), ["1. e4 e5", "2. Nf3 Nc6"])

    def test_failed_detection_keeps_stockfish_move_and_leaves_only_the_reply(self):
        self.play_first_exchange()
        self.see(table("e4", "e5"))          # SPACE with only Stockfish's move played
        self.assertEqual(self.moves(), ["1. e4 e5"])
        self.assertEqual(self.app.engine_move, chess.Move.from_uci("e7e5"))   # still pending
        self.assertTrue(self.app.status[0].startswith("No reply fits"))
        self.see(table("e4", "e5", "Nf3"))   # now the reply is there
        self.assertEqual(self.moves(), ["1. e4 e5", "2. Nf3"])

    def test_nothing_changed_is_never_read_as_no_move(self):
        self.play_first_exchange()
        self.see(table("e4"))                # the table still shows the old position
        self.assertEqual(self.moves(), ["1. e4 e5"])
        self.assertIsNotNone(self.app.engine_move)

    def test_undo_restores_stockfish_pending_move(self):
        self.play_first_exchange()
        self.see(table("e4", "e5", "Nf3"))
        self.app._poll_engine()              # ...Nc6 pending
        self.app.undo()                      # undoes the last SPACE press (Nf3) and ...Nc6
        self.assertEqual(self.moves(), ["1. e4 e5"])
        self.assertEqual(self.app.engine_move, chess.Move.from_uci("e7e5"))
        self.assertEqual(self.app.board.move_stack[-1], self.app.engine_move)
        self.assertEqual(self.app.reference_board().fen(), table("e4").fen())
        self.see(table("e4", "e5", "d4"))    # and a different reply can be detected
        self.assertEqual(self.moves(), ["1. e4 e5", "2. d4"])

    def test_turning_the_opponent_off_takes_the_pending_move_back(self):
        self.play_first_exchange()
        self.app.toggle_engine()
        self.assertEqual(self.moves(), ["1. e4"])
        self.assertIsNone(self.app.engine_move)

    def test_new_game_acts_on_the_first_press(self):
        self.play_first_exchange()
        self.app.new_game()                  # no "press again to confirm"
        self.assertEqual(self.app.board.fen(), chess.STARTING_FEN)
        self.assertTrue(self.app.awaiting_setup)
        self.assertIsNone(self.app.engine_move)

    def test_import_fen_acts_on_the_first_press(self):
        fen = "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1"
        self.play_first_exchange()
        with mock.patch.object(main, "paste_text", lambda: fen):
            self.app.import_fen()            # a game is in progress: still no confirmation
        self.assertEqual(self.app.board.fen(), fen)
        self.assertTrue(self.app.awaiting_setup)


class TestLoadAndReset(FlowCase):
    """After Load position / Import FEN / Reset reference nothing may stay pending."""

    engine_sans = ["e5", "Nc6", "a6", "Rd7"]

    def import_fen(self, fen):
        with mock.patch.object(main, "paste_text", lambda: fen):
            self.app.import_fen()

    def assert_nothing_pending(self):
        app = self.app
        self.assertIsNone(app.engine_move)
        self.assertEqual((app.engine_san, app.engine_speech), ("", ""))
        self.assertIsNone(app.engine_future)

    def test_loaded_fen_with_white_to_move_detects_exactly_one_move(self):
        # The reported case: the loaded position already holds Stockfish's ...Rd8.
        fen = "3r3r/4k3/8/8/8/8/5PPP/6K1 w - - 0 1"
        self.app.engine = FakeEngine(["Rd7"])
        self.import_fen(fen)
        self.assert_nothing_pending()
        self.show(chess.Board(fen))
        self.app.clock_press()                           # reference of the loaded position
        after = chess.Board(fen)
        after.push_san("Kf1")                            # g1 -> f1
        with contextlib.redirect_stdout(io.StringIO()) as log:
            self.see(after)
        self.assertEqual(self.moves(), ["1. Kf1"])
        self.assertEqual(self.app.last_detection, ("single-ply", fen))
        self.assertIn("single-ply detection", log.getvalue())
        self.assertIn(fen, log.getvalue())               # the assumed reference is logged
        self.app._poll_engine()                          # and Stockfish then replies as usual
        self.assertEqual(self.moves(), ["1. Kf1 Rd7"])

    def test_loaded_fen_with_black_to_move_has_stockfish_move_first(self):
        fen = "4k3/8/8/8/8/8/4P3/4K3 b - - 0 1"
        self.app.engine = FakeEngine(["Kd7", "Kd6"])
        self.import_fen(fen)
        self.assert_nothing_pending()
        self.show(chess.Board(fen))
        self.app.clock_press()                           # reference: now Stockfish is asked
        self.app._poll_engine()
        self.assertEqual(self.moves(), ["1... Kd7"])     # in the move list at once
        self.assertEqual(self.app.engine_move, chess.Move.from_uci("e8d7"))
        played = chess.Board(fen)
        played.push_san("Kd7")
        played.push_san("e4")                            # Stockfish's move, then my reply
        self.see(played)
        self.assertEqual(self.moves(), ["1... Kd7", "2. e4"])
        self.assertEqual(self.app.last_detection[0], "two-ply")

    def test_load_position_on_the_current_position_clears_the_pending_move(self):
        # The picker's "current position" used to return early and keep Rd8-like moves pending.
        self.play_first_exchange()
        self.show(table("e4", "e5"))                     # I set the table to the diagram
        self.app.start_picker()
        self.app.load_picked()                           # pick_ply == the current position
        self.assert_nothing_pending()
        self.assertTrue(self.app.awaiting_setup)
        self.assertEqual(self.moves(), ["1. e4 e5"])     # history kept for display
        self.app.clock_press()                           # reference
        self.see(table("e4", "e5", "Nf3"))
        self.assertEqual(self.moves(), ["1. e4 e5", "2. Nf3"])
        self.assertEqual(self.app.last_detection[0], "single-ply")

    def test_reset_reference_when_the_table_shows_stockfish_move(self):
        self.play_first_exchange()
        self.show(table("e4", "e5"))                     # fixed the board to match the diagram
        self.app.retake_reference()
        self.assert_nothing_pending()
        self.assertEqual(self.moves(), ["1. e4 e5"])
        self.see(table("e4", "e5", "Nf3"))
        self.assertEqual(self.moves(), ["1. e4 e5", "2. Nf3"])
        self.assertEqual(self.app.last_detection[0], "single-ply")

    def test_reset_reference_before_playing_stockfish_move_keeps_it_pending(self):
        self.play_first_exchange()
        self.show(table("e4"))                           # Stockfish's move not played yet
        self.app.retake_reference()
        self.assertEqual(self.app.engine_move, chess.Move.from_uci("e7e5"))
        self.see(table("e4", "e5", "Nf3"))
        self.assertEqual(self.moves(), ["1. e4 e5", "2. Nf3"])
        self.assertEqual(self.app.last_detection[0], "two-ply")

    def test_failed_detection_then_load_leaves_no_state_behind(self):
        self.play_first_exchange()
        self.see(table("e4", "e5"))                      # no reply: fails
        self.assertTrue(self.app.status[0].startswith("No reply fits"))
        self.assertIsNotNone(self.app.scores)
        fen = "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1"
        self.app.engine = FakeEngine(["Kd7"])
        self.import_fen(fen)
        app = self.app
        self.assert_nothing_pending()
        self.assertEqual((app.presses, app.highlight, app.reference, app.scores, app.last_detection),
                         ([], set(), None, None, None))
        self.assertFalse(app.occupancy.ready)
        self.assertTrue(app.awaiting_setup)
        self.assertEqual(app.board.fen(), fen)
        self.show(chess.Board(fen))
        app.clock_press()
        after = chess.Board(fen)
        after.push_san("e4")
        self.see(after)
        self.assertEqual(self.moves(), ["1. e4"])
        self.assertEqual(app.last_detection, ("single-ply", fen))

    def test_safety_net_when_the_reference_already_shows_stockfish_move(self):
        # The reference was taken after ...e5 although the app still had it pending.
        self.play_first_exchange()
        self.image = render_position(table("e4", "e5"))
        self.app.reference = self.image                  # (as if R had been pressed there)
        self.app.occupancy.learn(self.image, table("e4", "e5"))
        with contextlib.redirect_stdout(io.StringIO()) as log:
            self.see(table("e4", "e5", "Nf3"))
        self.assertEqual(self.moves(), ["1. e4 e5", "2. Nf3"])
        self.assertIsNone(self.app.engine_move)
        self.assertIn("Safety net", log.getvalue())
        self.assertEqual(self.app.last_detection, ("single-ply", table("e4", "e5").fen()))

    def test_safety_net_does_not_fire_when_nothing_was_played(self):
        # SPACE pressed with nothing played: not a license to forget Stockfish's move.
        self.play_first_exchange()
        self.see(table("e4"))
        self.assertEqual(self.app.engine_move, chess.Move.from_uci("e7e5"))
        self.assertEqual(self.moves(), ["1. e4 e5"])

    def test_new_game_clears_everything_too(self):
        self.play_first_exchange()
        self.app.new_game()
        self.assert_nothing_pending()
        self.assertEqual((self.app.presses, self.app.reference, self.app.scores), ([], None, None))
        self.assertTrue(self.app.awaiting_setup)


class TestSavePgnButton(FlowCase):
    def test_saves_the_whole_game_with_stockfish_named(self):
        import tempfile
        from pathlib import Path
        from chess_logic import game_record
        self.play_first_exchange()                       # 1. e4 e5 (Stockfish's move pending)
        self.see(table("e4", "e5", "Nf3"))
        with tempfile.TemporaryDirectory() as folder:
            with mock.patch.object(game_record, "GAMES_DIR", Path(folder)), \
                 mock.patch.object(main, "save_pgn", lambda b, w, k: game_record.save_pgn(b, w, k, Path(folder))):
                self.app.save_pgn_file()
            files = list(Path(folder).glob("game_*.pgn"))
            self.assertEqual(len(files), 1)
            text = files[0].read_text(encoding="utf-8")
        self.assertIn('[White "Player"]', text)
        self.assertIn('[Black "Stockfish (level 10)"]', text)
        self.assertIn("1. e4 e5 2. Nf3", text)
        self.assertTrue(self.app.status[0].startswith("Saved games/game_"))

    def test_no_moves_nothing_saved(self):
        with mock.patch.object(main, "save_pgn") as saver:
            self.app.save_pgn_file()
        saver.assert_not_called()
        self.assertEqual(self.app.status, ["No moves to save yet."])

    def test_both_sides_yourself_names_two_players(self):
        self.app.engine_on = False
        self.assertEqual(self.app.player_names(), ("Player", "Player"))
        self.app.engine_on, self.app.human_color = True, chess.BLACK
        self.assertEqual(self.app.player_names(), ("Stockfish (level 10)", "Player"))


if __name__ == "__main__":
    unittest.main()
