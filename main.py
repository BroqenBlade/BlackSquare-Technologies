"""ChessBot game loop — test mode: you play both sides, the camera follows the game.

Run from the project root (or double-click ChessBot.bat):
    python main.py            # camera 0
    python main.py 1          # another camera

On start, set up the pieces in the starting position: the calibration screen finds
the board automatically (or lets you click the corners, or keep the saved
calibration). Pressing ENTER there also takes the reference snapshot, and the game
window opens ready for White's first move.

The window shows the top-down board view (left) and the game panel (right): the
current position, the moves so far in chess notation, and buttons.

Playing: make a move on the board, take your hand away, then press SPACE (the
simulated chess clock). The most likely legal move is applied, with a "low
confidence" warning when the evidence is weak: press U if it was wrong. Only when no
legal move fits, or two moves fit almost equally well, is nothing applied: fix the
board and press SPACE again.

Keys / buttons:
  SPACE  clock press (or "take the reference" after New game / Load position)
  U      undo the last move (e.g. a wrong low-confidence detection)
  R      Reset reference: the current view becomes the new reference for the game's
         current position. Use it after a lighting change or after straightening pieces.
  C      Calibrate: find the board again, after the camera or the board moved.
         The game is kept and the reference is retaken when you accept.
  L      Load position: pick an earlier move (click it, or use the left/right arrows)
         and continue the game from there; the later moves are dropped.
  N      New game (press twice to confirm)
  Q      quit

The game is saved to saved_game.pgn after every change, as a record of the game.
"""

import sys
import time

import chess
import cv2
import numpy as np

from chess_logic.game_record import SAVE_FILE, board_at_ply, move_list_lines, ply_label, save_game
from ui.game_panel import GAME_BUTTONS, PICKER_BUTTONS, button_at, draw_panel, token_at
from vision.board_view import BOARD_PX, compute_warp, draw_grid, warp_frame
from vision.calibrate import calibration_screen
from vision.calibration_file import corners_for_frame, load_calibration
from vision.camera import frame_size, open_camera, read_frame
from vision.move_detector import (
    draw_heatmap,
    match_move,
    square_change_scores,
    take_snapshot,
    top_changes,
)

WINDOW = "ChessBot"
ENTER, ESC = 13, 27
LEFT_KEYS = (2424832, 65361)    # left arrow, as returned by cv2.waitKeyEx (Windows, Linux)
RIGHT_KEYS = (2555904, 65363)   # right arrow
CONFIRM_SECONDS = 4             # time to press New game a second time


def side_to_move(board: chess.Board) -> str:
    return "White" if board.turn == chess.WHITE else "Black"


class ChessBotApp:
    def __init__(self, cap, camera_index, corners):
        self.cap, self.camera_index = cap, camera_index
        self.corners = corners
        self.matrix = compute_warp(corners)
        self.board = chess.Board()
        self.reference = None        # snapshot of the last accepted position
        self.history = []            # earlier references, one per move since the last setup (undo)
        self.awaiting_setup = True   # next SPACE takes the reference instead of detecting
        self.scores = None           # change scores of the last clock press (heatmap)
        self.highlight = set()       # squares of the last detected move
        self.status = ["Set up the starting position,", "then press SPACE."]
        self.pending_click = None    # (x, y) of a click in the panel, handled in the main loop
        self.tokens = []             # clickable moves, from the last panel drawing
        self.picking = False         # True while choosing a position to load
        self.pick_ply = 0            # the position previewed in the picker
        self.confirm_new_until = 0.0  # New game was pressed once, until this time

    # ----------------------------------------------------------------- setup states

    def _wait_for_setup(self, headline):
        self.awaiting_setup = True
        self.reference, self.scores, self.highlight = None, None, set()
        self.history = []  # old snapshots don't match the new setup
        self.status = [headline, "Set up the diagram's position,", "then press SPACE."]

    def new_game(self):
        if self.board.move_stack and time.monotonic() > self.confirm_new_until:
            self.confirm_new_until = time.monotonic() + CONFIRM_SECONDS
            self.status = ["Press N / New game again to confirm:", "the current game will be lost."]
            return
        self.confirm_new_until = 0.0
        self.board = chess.Board()
        self._wait_for_setup("New game.")
        print("\nNew game. Set up the starting position, then press SPACE.")

    def retake_reference(self, headline: str = "Reference reset."):
        """The current view becomes the reference for the game's current position."""
        self.reference = take_snapshot(self.cap, self.matrix)
        self.awaiting_setup = False
        self.scores, self.highlight = None, set()
        self.status = [headline, f"{side_to_move(self.board)} to move: play, then SPACE."]
        print(" ".join(self.status))

    def recalibrate(self):
        cv2.destroyWindow(WINDOW)
        corners = calibration_screen(self.cap, self.camera_index, saved=self.corners,
                                     instruction="Keep the game's current position on the board.")
        self._open_window()
        if corners is None:
            self.status = ["Calibration cancelled: nothing changed."]
            return
        self.corners, self.matrix = corners, compute_warp(corners)
        self.history = []  # old snapshots were taken with the old calibration
        self.retake_reference("Recalibrated (game kept).")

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
        if self.pick_ply == len(self.board.move_stack):
            self.status = ["That's the current position: nothing changed."]
            return
        label = ply_label(self.board, self.pick_ply)
        dropped = len(self.board.move_stack) - self.pick_ply
        self.board = board_at_ply(self.board, self.pick_ply)
        save_game(self.board)
        self._wait_for_setup(f"Loaded position after {label}.")
        print(f"\nLoaded the position after {label} ({dropped} later half-moves dropped).")
        print(self.board)
        print("Set up this position on the board, then press SPACE.")

    # ---------------------------------------------------------------------- moves

    def undo(self):
        if not self.board.move_stack:
            self.status = ["Nothing to undo."]
            return
        move = self.board.pop()
        san = self.board.san(move)  # SAN is written from the position before the move
        save_game(self.board)
        self.scores, self.highlight = None, set()
        print(f"\nUndid {san}.")
        print(self.board)
        if self.history:
            # Compare the next press against the snapshot taken before that move.
            self.reference = self.history.pop()
            self.status = [f"Undid {san}. {side_to_move(self.board)} to move.",
                           "Fix the board if needed, then SPACE."]
        else:
            # That move was made before the last setup: no matching snapshot to go back to.
            self._wait_for_setup(f"Undid {san}.")

    def clock_press(self):
        if self.awaiting_setup or self.reference is None:
            self.retake_reference("Reference taken.")
            return
        if self.board.is_game_over():
            self.status = [f"Game over: {self.board.result()}.", "N = new game."]
            return

        snapshot = take_snapshot(self.cap, self.matrix)
        self.scores = square_change_scores(self.reference, snapshot)
        result = match_move(self.board, self.scores)

        print(f"\nChanged: {top_changes(self.scores)}")
        if result.move is None:
            # Keep the reference: the next press compares against the last accepted position.
            self.highlight = set()
            if result.runner_up is not None:
                best = result.candidates[0][0]
                headline = (f"Ambiguous: {self.board.san(best)} "
                            f"or {self.board.san(result.runner_up)}?")
            else:
                headline = "No legal move fits the change."
            self.status = [headline, "Board not updated.", "Fix the board, then SPACE (or R)."]
            print(result.reason)
            if result.candidates:
                print("  Top candidates: " + ", ".join(
                    f"{self.board.san(m)} ({sc:.0f})" for m, sc in result.candidates))
            print("  Board not updated. Fix the board and press SPACE again, "
                  "or R to reset the reference.")
            return

        number = self.board.fullmove_number
        dots = "." if self.board.turn == chess.WHITE else "..."
        san = self.board.san(result.move)
        self.board.push(result.move)
        self.history.append(self.reference)
        self.reference = snapshot  # the next move is compared against this position
        self.highlight = result.squares
        save_game(self.board)

        print(f"{number}{dots} {san}   ({result.move.uci()}, score {result.score:.0f})")
        if not result.confident:
            print(f"  WARNING: {result.reason}  Press U to undo if it's wrong.")
        print(self.board)
        if self.board.is_game_over():
            self.status = [f"{san}: game over, {self.board.result()}.", "N = new game."]
            print(f"Game over: {self.board.result()}")
            return
        check = " Check!" if self.board.is_check() else ""
        if result.confident:
            self.status = [f"Last: {number}{dots} {san}.{check}", f"{side_to_move(self.board)} to move."]
        else:
            self.status = [f"Applied {san} (low confidence).{check}",
                           "U = undo if it's wrong.", f"{side_to_move(self.board)} to move."]

    # -------------------------------------------------------------- main loop

    def on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and x >= BOARD_PX:  # click in the panel
            self.pending_click = (x - BOARD_PX, y)

    def _open_window(self):
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)  # real size: click positions = pixels
        cv2.setMouseCallback(WINDOW, self.on_mouse)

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
        elif key == ord("r") or action == "reset":
            self.retake_reference()
        elif key == ord("n") or action == "new":
            self.new_game()
        elif key == ord("l") or action == "load":
            self.start_picker()
        elif key == ord("c") or action == "calibrate":
            self.recalibrate()
        return True

    def run(self):
        self._open_window()
        while True:
            view = warp_frame(read_frame(self.cap), self.matrix)
            if self.scores is not None and not self.picking:
                draw_heatmap(view, self.scores, self.highlight)
            draw_grid(view)
            if self.picking:
                panel, self.tokens = draw_panel(self.board, self.picker_status(),
                                                PICKER_BUTTONS, self.pick_ply)
            else:
                panel, self.tokens = draw_panel(self.board, self.status, GAME_BUTTONS)
            cv2.imshow(WINDOW, np.hstack([view, panel]))

            # waitKeyEx also reports the arrow keys, which waitKey cuts off.
            raw = cv2.waitKeyEx(1)
            key = raw & 0xFF if 0 <= raw < 256 else raw
            click, self.pending_click = self.pending_click, None
            buttons = PICKER_BUTTONS if self.picking else GAME_BUTTONS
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
        corners = calibration_screen(cap, camera_index, saved)
        if corners is None:
            print("Quit during calibration.")
            return 0

        app = ChessBotApp(cap, camera_index, corners)
        print("Keys: SPACE = clock, U = undo, R = reset reference, C = calibrate, "
              "L = load position, N = new game, Q = quit")
        # The board was set up during calibration: take the reference right away.
        app.retake_reference("Ready.")
        app.run()
    except RuntimeError as err:
        print(err)
        return 1
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print(f"\nGame so far: {' '.join(move_list_lines(app.board)) or '(no moves)'}")
    if app.board.move_stack:
        print(f"Saved in {SAVE_FILE.name}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
