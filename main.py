"""ChessBot game loop: play against Stockfish on your physical board, or both sides yourself.

Run from the project root (or double-click ChessBot.bat):
    python main.py            # camera 0
    python main.py 1          # another camera

On start, set up the pieces in the starting position: the calibration screen finds
the board automatically (or lets you click the corners, or keep the saved
calibration). Pressing ENTER there also takes the reference snapshot, and the game
window opens.

Against Stockfish (the default, if engines/stockfish.exe is there), SPACE is only
pressed after YOUR move, like a chess clock:
  1. Play your move, press SPACE.
  2. Stockfish thinks for about a second, says its move aloud and shows it in the
     panel ("Stockfish plays: Nf3"). The move is on the move list and the diagram
     right away: it is certain.
  3. Play Stockfish's move on the board for it, THEN your own next move, then press
     SPACE. Pressing SPACE always means you played a reply: the camera only looks at
     that still snapshot and works out YOUR move from what changed and what now stands
     on each square (empty / white / black; see match_engine_then_reply in
     vision/move_detector.py and vision/occupancy.py). If it can't, nothing is
     applied (Stockfish's move stays): fix the board and press SPACE again.
  Choose your colour with W (or the button): if Stockfish has White, it moves first.

Detection: the most likely legal move is applied, with a "low confidence" warning when
the evidence is weak: press U if it was wrong. Only when no legal move fits, or two
fit almost equally well, is nothing applied: fix the board and press SPACE again.

Keys / buttons:
  SPACE  after your move (or "take the reference" after New game / Load position)
  U      undo the last SPACE press (Stockfish's move is then announced again)
  V      say Stockfish's move again          M  voice on/off
  O      opponent: Stockfish / none (you play both sides)
  W      play White / Black                   - / +  Stockfish strength (level 0-20)
  R      Reset reference: the current view becomes the new reference for the game's
         current position. Use it after a lighting change or after straightening pieces.
  C      Calibrate: find the board again, after the camera or the board moved.
         The game is kept and the reference is retaken when you accept.
  F      Copy the current position's FEN to the clipboard
  P      Save the whole game as a PGN file in games/ (date and time in the name;
         names the players, includes the result and any custom start position)
  I      Import a FEN from the clipboard: start a custom game from that position
         Set it up on the board, then SPACE.
  L      Load position: pick an earlier move (click it, or use the left/right arrows)
         and continue the game from there; the later moves are dropped.
  N      New game
  Q      quit

The game is saved to saved_game.pgn after every change, as a record of the game.
"""

import sys
from dataclasses import dataclass

import chess
import cv2
import numpy as np

from chess_logic.engine import ChessEngine, EngineNotFound
from chess_logic.game_record import (
    SAVE_FILE,
    board_at_ply,
    board_from_fen,
    move_list_lines,
    ply_label,
    save_game,
    save_pgn,
)
from chess_logic.speech_text import game_over_speech, move_to_speech
from ui.clipboard import copy_text, paste_text
from ui.game_panel import PICKER_BUTTONS, button_at, draw_panel, game_buttons, token_at
from ui.voice import Voice
from vision.board_view import BOARD_PX, compute_warp, draw_grid, warp_frame
from vision.calibrate import calibration_screen
from vision.calibration_file import corners_for_frame, load_calibration
from vision.camera import frame_size, open_camera, read_frame
from vision.occupancy import OccupancyModel, classify_squares, occupant_of
from vision.move_detector import (
    draw_heatmap,
    match_engine_then_reply,
    match_move,
    noise_threshold,
    square_change_scores,
    take_snapshot,
    top_changes,
)

WINDOW = "ChessBot"
TABLE_MARGIN = 0.5              # R: the table must look this much more like 'before' to keep a pending move
ENTER, ESC = 13, 27
LEFT_KEYS = (2424832, 65361)    # left arrow, as returned by cv2.waitKeyEx (Windows, Linux)
RIGHT_KEYS = (2555904, 65363)   # right arrow


def side_name(color: chess.Color) -> str:
    return "White" if color == chess.WHITE else "Black"


@dataclass
class Press:
    """What one accepted SPACE press did, so that Undo can revert it exactly."""
    plies: int                       # half-moves it added: your reply (1), or 0 for a final engine move
    reference: np.ndarray            # the reference snapshot before it
    engine_move: chess.Move | None   # the Stockfish move that was pending before it (already
                                     # on the board; you were to play it, then your reply)


class ChessBotApp:
    def __init__(self, cap, camera_index, corners, engine: ChessEngine | None, voice: Voice):
        self.cap, self.camera_index = cap, camera_index
        self.corners = corners
        self.matrix = compute_warp(corners)
        self.board = chess.Board()
        self.reference = None        # snapshot of the last accepted position
        self.presses = []            # accepted presses since the last setup (for undo)
        self.awaiting_setup = True   # next SPACE takes the reference instead of detecting
        self.scores = None           # change scores of the last clock press (heatmap)
        self.highlight = set()       # squares of the last detected move(s)
        self.status = ["Set up the starting position,", "then press SPACE."]
        self.pending_click = None    # (x, y) of a click in the panel, handled in the main loop
        self.tokens = []             # clickable moves, from the last panel drawing
        self.picking = False         # True while choosing a position to load
        self.pick_ply = 0            # the position previewed in the picker

        # Playing against the engine
        self.engine, self.voice = engine, voice
        self.engine_on = engine is not None
        self.human_color = chess.WHITE
        self.engine_move = None      # Stockfish's announced move. It is ALREADY on self.board (the
                                     # last half-move); the physical board and the reference
                                     # snapshot haven't seen it yet. Cleared by the next SPACE.
        self.last_detection = None   # (mode, FEN the reference is assumed to show) of the last SPACE
        self.engine_san = ""         # its notation and spoken form, from before it was pushed
        self.engine_speech = ""
        self.occupancy = OccupancyModel()  # what empty / white / black squares look like
        self.engine_future = None    # Stockfish thinking in the background
        self.future_fen = None       # the position it is thinking about

    # ------------------------------------------------------------------ engine turns

    def engine_to_move(self) -> bool:
        return self.engine_on and self.board.turn != self.human_color and not self.board.is_game_over()

    def reference_board(self) -> chess.Board:
        """The position at the reference snapshot: the game without Stockfish's pending
        move (which is on self.board but not yet on the physical board)."""
        board = self.board.copy()
        if self.engine_move is not None:
            board.pop()
        return board

    def _forget_engine_move(self):
        """The position or the settings changed: any planned engine move is obsolete.
        Only for when self.board has been replaced; see _cancel_engine_move otherwise."""
        self.engine_move, self.engine_future, self.future_fen = None, None, None

    def _cancel_engine_move(self):
        """Take Stockfish's pending move off the board again, and stop its thinking."""
        if self.engine_move is not None:
            self.board.pop()
            save_game(self.board)
        self._forget_engine_move()

    def _maybe_start_engine(self):
        """If it's Stockfish's turn (and the board is ready), let it think."""
        if (self.engine_to_move() and not self.awaiting_setup
                and self.engine_move is None and self.engine_future is None):
            self.future_fen = self.board.fen()
            self.engine_future = self.engine.think(self.board)
            self.status = ["Stockfish is thinking..."]

    def _poll_engine(self):
        """Called every frame: when Stockfish has answered, announce its move."""
        if self.engine_future is None or not self.engine_future.done():
            return
        future, fen = self.engine_future, self.future_fen
        self.engine_future, self.future_fen = None, None
        try:
            move = future.result()
        except Exception as err:  # the engine crashed or was closed
            self.status = ["Stockfish failed:", str(err)[:45]]
            print(f"Stockfish error: {err}")
            return
        if fen != self.board.fen() or not self.engine_to_move():
            self._maybe_start_engine()  # stale answer (the position changed): ask again
            return
        # Stockfish's move is certain: it goes onto the board (move list, diagram) right
        # away. Only your reply, played after it, is left to be detected on SPACE.
        self.engine_move = move
        self.engine_san = self.board.san(move)
        self.engine_speech = move_to_speech(self.board, move)
        self.board.push(move)
        save_game(self.board)
        self.announce_engine_move()

    def announce_engine_move(self):
        if self.engine_move is None:
            return
        self.voice.say(self.engine_speech)
        self.status = [f"Stockfish plays: {self.engine_san}", "Play it, then your move, then SPACE."]
        print(f"\nStockfish plays {self.engine_san}. Play it on the board, then your move, "
              "then SPACE.")

    def toggle_engine(self):
        if self.engine is None:
            self.status = ["Stockfish not found:", "put it at engines/stockfish.exe."]
            return
        self.engine_on = not self.engine_on
        self._cancel_engine_move()
        self.status = ["Opponent: Stockfish." if self.engine_on else "You play both sides."]
        self._maybe_start_engine()

    def toggle_side(self):
        if not self.engine_on:
            return
        self.human_color = not self.human_color
        self._cancel_engine_move()
        self.status = [f"You play {side_name(self.human_color)}."]
        self._maybe_start_engine()

    def change_skill(self, delta: int):
        if not self.engine_on:
            return
        level = self.engine.set_skill(self.engine.skill + delta)
        self.status = [f"Stockfish level {level}/20.", "(Applies from its next move.)"]

    # ----------------------------------------------------------------- setup states

    def _load_position(self, board: chess.Board, headline: str):
        """THE one place where the game is replaced by `board` (new game, Load position,
        Import FEN) and every bit of detection state is dropped. `board` may carry a move
        history (it is shown in the move list) but it is never used for detection:
        the position is taken as it stands, the side to move is board.turn, and no
        Stockfish move is pending, even if the last move in the history was Stockfish's.

        The next SPACE takes the reference snapshot of the table, which must show the
        diagram. If it is then Stockfish's turn it is asked for its move (see
        retake_reference); otherwise the following SPACE detects exactly one move: yours.
        """
        self.board = board
        self.awaiting_setup = True
        self.reference = None                     # no snapshot of this position yet
        self.scores, self.highlight = None, set()  # the last heatmap / detected squares
        self.presses = []                         # undo data: old snapshots don't match
        self.occupancy = OccupancyModel()         # what the squares looked like: neither
        self.engine_move, self.engine_san, self.engine_speech = None, "", ""  # no pending move
        self.engine_future, self.future_fen = None, None                    # no thinking
        self.last_detection = None
        self.status = [headline, "Set up the diagram's position,", "then press SPACE."]

    def _wait_for_setup(self, headline):
        """Same position, but its snapshots are obsolete (used by Undo)."""
        self._load_position(self.board, headline)

    def new_game(self):
        self._load_position(chess.Board(), "New game.")
        print("\nNew game. Set up the starting position, then press SPACE.")

    def retake_reference(self, headline: str = "Reference reset."):
        """The current view becomes the reference for the game's current position."""
        self.reference = take_snapshot(self.cap, self.matrix)
        if self.engine_move is not None and not self._table_is_before_engine_move():
            # The table already shows Stockfish's move (it matches the diagram, e.g. after
            # fixing the board following a failed detection): nothing is pending any more.
            # Its move stays in the move list; the next SPACE detects ONE move: yours.
            print(f"  Reset reference: the table already shows Stockfish's {self.engine_san}.")
            self.engine_move, self.engine_san, self.engine_speech = None, "", ""
            self.presses = []  # their snapshots were taken around a position that is gone
        self.occupancy.learn(self.reference, self.reference_board())
        self.awaiting_setup = False
        self.scores, self.highlight = None, set()
        if self.engine_move is not None:
            self.announce_engine_move()  # still waiting for Stockfish's move to be played
        else:
            self.status = [headline, f"{side_name(self.board.turn)} to move: play, then SPACE."]
            print(" ".join(self.status))
            self._maybe_start_engine()

    def _table_is_before_engine_move(self) -> bool:
        """With Stockfish's move pending: does the current view show the position BEFORE
        it (the normal case: you haven't played it yet), or AFTER it (it matches the
        diagram)? Decided by what stands on the squares (vision/occupancy.py), which
        differ on the two squares of the move; without a trained classifier, or if it
        isn't clearly "before", the diagram wins: "after"."""
        classes = classify_squares(self.occupancy, self.reference, self.reference)
        if classes is None:
            return False

        def mismatch(board):
            return sum(seen.confidence * (1.0 - seen.probs[occupant_of(board, chess.parse_square(name))])
                       for name, seen in classes.items())
        before, after = mismatch(self.reference_board()), mismatch(self.board)
        print(f"  Table vs position before Stockfish's move: {before:.2f}, after it: {after:.2f}.")
        return before + TABLE_MARGIN < after

    def recalibrate(self):
        cv2.destroyWindow(WINDOW)
        corners = calibration_screen(self.cap, self.camera_index, saved=self.corners,
                                     instruction="Keep the game's current position on the board.")
        self._open_window()
        if corners is None:
            self.status = ["Calibration cancelled: nothing changed."]
            return
        self.corners, self.matrix = corners, compute_warp(corners)
        self.presses = []  # old snapshots were taken with the old calibration
        self.retake_reference("Recalibrated (game kept).")

    # ------------------------------------------------------------------------ FEN

    def copy_fen(self):
        """Copy the FEN of the game's current position to the clipboard. It includes
        Stockfish's announced move, which is on the board even if not yet played."""
        fen = self.board.fen()
        print(f"\nFEN: {fen}")
        if copy_text(fen):
            self.status = ["FEN copied to the clipboard.", f"{side_name(self.board.turn)} to move."]
        else:
            self.status = ["Couldn't use the clipboard.", "The FEN is printed in the console."]

    def player_names(self) -> tuple[str, str]:
        """(White, Black) for the PGN: you, and Stockfish with its level, or you twice."""
        if not self.engine_on:
            return "Player", "Player"
        stockfish = f"Stockfish (level {self.engine.skill})"
        return ("Player", stockfish) if self.human_color == chess.WHITE else (stockfish, "Player")

    def save_pgn_file(self):
        """Save the whole game as a new PGN file in games/ (never overwrites another)."""
        if not self.board.move_stack:
            self.status = ["No moves to save yet."]
            return
        white, black = self.player_names()
        try:
            path = save_pgn(self.board, white, black)
        except OSError as err:
            self.status = ["Couldn't save the PGN:", str(err)[:45]]
            print(f"\nSave PGN failed: {err}")
            return
        result = self.board.result()
        self.status = [f"Saved games/{path.name}", f"{len(self.board.move_stack)} half-moves, result {result}."]
        print(f"\nSaved the game to {path}")

    def import_fen(self):
        """Start a custom game from the FEN on the clipboard."""
        text = paste_text()
        if text is None:
            self.status = ["The clipboard has no text.", "Copy a FEN first, then press I."]
            return
        try:
            board = board_from_fen(text)
        except ValueError as err:
            self.status = ["Clipboard is not a usable FEN:", str(err)[:48]]
            print(f"\nImport FEN failed: {err}")
            return
        self._load_position(board, f"FEN loaded: {side_name(board.turn)} to move.")
        save_game(self.board)
        print(f"\nLoaded custom position: {board.fen()}")
        print(board)
        print("Set up this position on the board, then press SPACE.")

    # -------------------------------------------------------------- load position

    def start_picker(self):
        if not self.board.move_stack:
            self.status = ["No moves yet: nothing to go back to."]
            return
        self.picking = True
        self.pick_ply = len(self.board.move_stack)

    def picker_status(self) -> list[str]:
        return ["Pick a position: click a move, or < >.",
                f"Showing: after {ply_label(self.board, self.pick_ply)}.",
                "Enter = load it, Esc = cancel."]

    def load_picked(self):
        self.picking = False
        # Also when the picked position is the current one: that is how you re-sync the
        # table with the diagram, e.g. after Stockfish's move (which is the last move of
        # the list). It is loaded like any other: nothing stays pending.
        label = ply_label(self.board, self.pick_ply)
        dropped = len(self.board.move_stack) - self.pick_ply
        self._load_position(board_at_ply(self.board, self.pick_ply),
                            f"Loaded position after {label}.")
        save_game(self.board)
        print(f"\nLoaded the position after {label} ({dropped} later half-moves dropped).")
        print(self.board)
        print("Set up this position on the board, then press SPACE.")

    # ---------------------------------------------------------------------- moves

    def _restore_pending_engine_move(self, move: chess.Move):
        """After an undo: Stockfish's `move` is the last half-move on the board again,
        announced and waiting to be played (with your reply) on the physical board."""
        before = self.board.copy()
        assert before.pop() == move
        self.engine_move, self.engine_san = move, before.san(move)
        self.engine_speech = move_to_speech(before, move)

    def undo(self):
        """Revert the last accepted SPACE press (your reply), and Stockfish's move too if
        it was announced since: it's then asked for again."""
        if self.engine_move is None and not self.board.move_stack:
            self.status = ["Nothing to undo."]
            return
        dropped = None
        if self.engine_move is not None:  # announced, not played yet: just take it back
            dropped = self.engine_san
            self.board.pop()
            self.engine_move = None
        self._forget_engine_move()
        self.scores, self.highlight = None, set()

        press = self.presses.pop() if self.presses else None
        if press is None and dropped is not None:
            save_game(self.board)
            self.status = [f"Stockfish's {dropped} dropped.", "It will think again."]
            print(f"\nDropped Stockfish's pending {dropped}.")
            self._maybe_start_engine()
            return
        plies = press.plies if press else 1
        undone = []
        for _ in range(plies):
            move = self.board.pop()
            undone.insert(0, self.board.san(move))  # SAN from the position before the move
        save_game(self.board)
        text = " ".join(undone) or "the last press"
        print(f"\nUndid {text}.")
        print(self.board)
        if press is None:
            # Made before the last setup: no matching snapshot to go back to.
            self._wait_for_setup(f"Undid {text}.")
            return
        self.reference = press.reference
        if press.engine_move is not None:
            # Back to: Stockfish's move announced, waiting to be played with your reply.
            self._restore_pending_engine_move(press.engine_move)
            self.announce_engine_move()
            self.status = [f"Undid {text}. Put the pieces back.",
                           f"Then Stockfish's {self.engine_san}, your move, SPACE."]
        else:
            self.status = [f"Undid {text}. Put the pieces back,",
                           "then play and press SPACE."]
            self._maybe_start_engine()

    def _engine_squares_unchanged(self) -> bool:
        """True if neither square of Stockfish's pending move shows any change."""
        threshold = noise_threshold(self.scores)
        move = self.engine_move
        return (self.scores[chess.square_name(move.from_square)] < threshold
                and self.scores[chess.square_name(move.to_square)] < threshold)

    def clock_press(self):
        """SPACE: you have played a move. Find out which one (see vision/move_detector.py).

        Pressing SPACE always means a move was played: there is no "nothing played"
        outcome. If Stockfish's move is pending, it is certain (already on self.board);
        the snapshot shows it plus your reply, and only the reply is unknown.
        """
        if self.awaiting_setup or self.reference is None:
            self.retake_reference("Reference taken.")
            return
        if self.board.is_game_over() and self.engine_move is None:
            self.status = [f"Game over: {self.board.result()}.", "N = new game."]
            return
        if self.engine_to_move() and self.engine_move is None:
            self.status = ["Stockfish is still thinking..."]
            return

        snapshot = take_snapshot(self.cap, self.matrix)
        self.scores = square_change_scores(self.reference, snapshot)
        classes = classify_squares(self.occupancy, self.reference, snapshot)
        print(f"\nChanged: {top_changes(self.scores)}")

        engine_move = self.engine_move
        mode = "two-ply" if engine_move is not None else "single-ply"
        self.last_detection = (mode, self.reference_board().fen())
        print(f"SPACE: {mode} detection. The reference is assumed to show: "
              f"{self.reference_board().fen()}")
        if engine_move is not None:
            print(f"  Stockfish's {self.engine_san} is certain; looking for your reply to it.")
            result = match_engine_then_reply(self.reference_board(), self.scores,
                                             engine_move, classes)
            new_moves = result.moves[1:] if result.moves else None

            def name(seq):
                return self.board.san(seq[1]) if len(seq) > 1 else f"Stockfish's {self.engine_san}"
            pair = (name(result.candidates[0][0]), name(result.runner_up)) if result.runner_up else None
            if new_moves is None and self._engine_squares_unchanged():
                # Safety net: neither square of Stockfish's move changed, so the reference
                # already shows it (the position was loaded / the reference taken after it).
                # Detect one move, mine, from the position that already contains it.
                single = match_move(self.board, self.scores, classes)
                if single.move is not None:
                    print(f"  Safety net: nothing changed on Stockfish's {self.engine_san} squares, "
                          "so the reference already shows it: single-ply detection instead.")
                    mode, engine_move, self.engine_move = "single-ply", None, None
                    self.last_detection = (mode, self.board.fen())
                    result, new_moves = single, [single.move]
        else:
            result = match_move(self.board, self.scores, classes)
            new_moves = [result.move] if result.move else None
        if engine_move is None:  # single-ply (also after the safety net): one move, yours
            pair = ((self.board.san(result.candidates[0][0]), self.board.san(result.runner_up))
                    if result.runner_up else None)

        if result.detail:
            print(f"  Candidates: {result.detail}")
        if new_moves is None:
            if result.breakdown:
                print(result.breakdown)
            self._reject(result, engine_move, pair)
            return

        # Accept: remember how to undo this press, then play your reply.
        self.presses.append(Press(len(new_moves), self.reference, engine_move))
        played = []
        for move in new_moves:
            number = self.board.fullmove_number
            dots = "." if self.board.turn == chess.WHITE else "..."
            played.append((f"{number}{dots} {self.board.san(move)}", self.board.san(move), move))
            self.board.push(move)
        self.reference = snapshot  # the next press is compared against this position
        self.highlight = result.squares
        self.engine_move = None
        if result.confident:  # only learn what empty / white / black look like from sure positions
            self.occupancy.learn(snapshot, self.board)
        save_game(self.board)

        for label, _, move in played:
            print(f"{label}   ({move.uci()})")
        if not result.confident:
            print(f"  WARNING: {result.reason}  Press U to undo if it's wrong.")
            if result.breakdown:
                print(result.breakdown)
        print(self.board)

        check = " Check!" if self.board.is_check() else ""
        if self.board.is_game_over():
            last = played[-1][0] if played else engine_move and self.engine_san
            self.status = [f"{last}: game over, {self.board.result()}.", "N = new game."]
            self.voice.say(game_over_speech(self.board))
            print(f"Game over: {self.board.result()}")
            return
        if engine_move is not None:
            self.status = [f"Seen: {self.engine_san}, then your {played[0][1]}.{check}"]
        else:
            self.status = [f"Last: {played[-1][0]}.{check}", f"{side_name(self.board.turn)} to move."]
        if not result.confident:
            self.status = [f"{self.status[0]} (low confidence)", "U = undo if it's wrong."]
        self._maybe_start_engine()

    def _reject(self, result, engine_move, pair):
        """Nothing applied: explain why. The reference is kept; Stockfish's move, which
        is certain, stays on the board: only your reply is still unknown.

        pair: (best, runner-up) move names when two candidates were too close.
        """
        self.highlight = set()
        if pair is not None:
            headline = f"Ambiguous: {pair[0]} or {pair[1]}?"
        elif engine_move is not None:
            headline = f"No reply fits after Stockfish's {self.engine_san}."
            self.voice.say(f"Stockfish played: {self.engine_speech}")
        else:
            headline = "No legal move fits the change."
        self.status = [headline, "Board not updated.", "Fix the board, then SPACE (or R)."]
        print(result.reason)
        print("  Board not updated. Fix the board and press SPACE again, "
              "or R to reset the reference.")

    # -------------------------------------------------------------- main loop

    def on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and x >= BOARD_PX:  # click in the panel
            self.pending_click = (x - BOARD_PX, y)

    def _open_window(self):
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)  # real size: click positions = pixels
        cv2.setMouseCallback(WINDOW, self.on_mouse)

    def _buttons(self):
        if self.picking:
            return PICKER_BUTTONS
        skill = self.engine.skill if self.engine else 0
        return game_buttons(self.engine_on, self.human_color == chess.WHITE, skill)

    def _handle_picker(self, key, action, click):
        """Input while picking a position. Returns False to quit."""
        if click is not None:
            ply = token_at(self.tokens, *click)
            if ply is not None:
                self.pick_ply = ply
        if key in LEFT_KEYS:
            self.pick_ply = max(0, self.pick_ply - 1)
        elif key in RIGHT_KEYS:
            self.pick_ply = min(len(self.board.move_stack), self.pick_ply + 1)
        elif key == ENTER or action == "pick_load":
            self.load_picked()
        elif key == ESC or action == "pick_cancel":
            self.picking = False
            self.status = ["Load position cancelled."]
        elif key == ord("q"):
            return False
        return True

    def _handle_game(self, key, action):
        """Input in normal game mode. Returns False to quit."""
        if key in (ord("q"), ESC):
            return False
        if key == ord(" "):
            self.clock_press()
        elif key == ord("u"):
            self.undo()
        elif key == ord("v"):
            self.announce_engine_move()
        elif key == ord("m"):
            on = self.voice.toggle()
            self.status = ["Voice on." if on else "Voice off (M to turn it back on)."]
        elif key == ord("o") or action == "toggle_engine":
            self.toggle_engine()
        elif key == ord("w") or action == "toggle_side":
            self.toggle_side()
        elif key in (ord("+"), ord("=")) or action == "skill_up":
            self.change_skill(+1)
        elif key == ord("-") or action == "skill_down":
            self.change_skill(-1)
        elif key == ord("r") or action == "reset":
            self.retake_reference()
        elif key == ord("n") or action == "new":
            self.new_game()
        elif key == ord("f") or action == "copy_fen":
            self.copy_fen()
        elif key == ord("p") or action == "save_pgn":
            self.save_pgn_file()
        elif key == ord("i") or action == "import_fen":
            self.import_fen()
        elif key == ord("l") or action == "load":
            self.start_picker()
        elif key == ord("c") or action == "calibrate":
            self.recalibrate()
        return True

    def run(self):
        self._open_window()
        while True:
            self._poll_engine()
            view = warp_frame(read_frame(self.cap), self.matrix)
            if self.scores is not None and not self.picking:
                draw_heatmap(view, self.scores, self.highlight)
            draw_grid(view)
            buttons = self._buttons()
            if self.picking:
                panel, self.tokens = draw_panel(self.board, self.picker_status(),
                                                buttons, self.pick_ply)
            else:
                big = bool(self.status) and self.status[0].startswith("Stockfish plays")
                panel, self.tokens = draw_panel(self.board, self.status, buttons,
                                                big_headline=big)
            cv2.imshow(WINDOW, np.hstack([view, panel]))

            # waitKeyEx also reports the arrow keys, which waitKey cuts off.
            raw = cv2.waitKeyEx(1)
            key = raw & 0xFF if 0 <= raw < 256 else raw
            click, self.pending_click = self.pending_click, None
            action = button_at(buttons, *click) if click else None

            keep_going = (self._handle_picker(key, action, click) if self.picking
                          else self._handle_game(key, action))
            if not keep_going:
                break
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break


def main() -> int:
    numbers = [a for a in sys.argv[1:] if a.isdigit()]
    saved_data = load_calibration()
    if numbers:
        camera_index = int(numbers[0])
    else:
        camera_index = saved_data["camera_index"] if saved_data else 0

    try:
        cap = open_camera(camera_index, 1280, 720)
    except RuntimeError as err:
        print(err)
        return 1

    width, height = frame_size(cap)
    saved = None
    if saved_data is not None and saved_data["camera_index"] == camera_index:
        saved = corners_for_frame(saved_data, width, height)

    try:
        engine = ChessEngine()
        print(f"Opponent: {engine.name}, level {engine.skill}/20.")
    except EngineNotFound as err:
        engine = None
        print(f"{err}\nYou'll play both sides.")
    voice = Voice()

    app = None
    try:
        corners = calibration_screen(cap, camera_index, saved)
        if corners is None:
            print("Quit during calibration.")
            return 0

        app = ChessBotApp(cap, camera_index, corners, engine, voice)
        print("Keys: SPACE = after your move, U = undo, V = repeat move, M = voice, "
              "O = opponent, W = colour, -/+ = strength, R = reset reference, "
              "C = calibrate, L = load position, F = copy FEN, I = import FEN, P = save PGN, N = new game, Q = quit")
        # The board was set up during calibration: take the reference right away.
        app.retake_reference("Ready.")
        app.run()
    except RuntimeError as err:
        print(err)
        return 1
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if engine is not None:
            engine.close()
        voice.close()

    print(f"\nGame so far: {' '.join(move_list_lines(app.board)) or '(no moves)'}")
    if app.board.move_stack:
        print(f"Saved in {SAVE_FILE.name}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
