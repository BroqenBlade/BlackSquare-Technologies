"""ChessBot game loop — test mode: you play both sides, the camera follows the game.

Run from the project root (after `python -m vision.calibrate`):
    python main.py

The window shows the top-down board view (left) and the game panel (right):
the current position, the moves so far in chess notation, and two buttons.

1. Set up the position shown in the panel's diagram, then press SPACE: this takes
   the reference snapshot.
2. Make a move on the board, take your hand away, then press SPACE (the simulated
   chess clock). The detected move is added to the move list and saved.
3. If no legal move matches, nothing changes: fix the board and press SPACE again.

Keys / buttons:
  SPACE  clock press (or "take the reference" right after a new game / resume)
  N      New game: back to the starting position
  L      Resume saved: reload the last saved game (saved_game.pgn)
  R      retake the reference snapshot without changing the game
  Q/Esc  quit

The game is saved after every detected move. "New game" doesn't touch the save
until the first move of the new game, so a mis-click can be undone with Resume.
"""

import sys

import chess
import cv2
import numpy as np

from chess_logic.game_record import SAVE_FILE, load_game, move_list_lines, save_game
from ui.game_panel import button_at, draw_panel
from vision.board_view import BOARD_PX, draw_grid, open_board_camera, warp_frame
from vision.camera import read_frame
from vision.move_detector import draw_heatmap, match_move, square_change_scores, take_snapshot

WINDOW = "ChessBot"


def side_to_move(board: chess.Board) -> str:
    return "White" if board.turn == chess.WHITE else "Black"


class ChessBotApp:
    def __init__(self, cap, matrix):
        self.cap, self.matrix = cap, matrix
        self.board = chess.Board()
        self.reference = None        # snapshot of the last accepted position
        self.awaiting_setup = True   # next SPACE takes the reference instead of detecting
        self.scores = None           # change scores of the last clock press (heatmap)
        self.highlight = set()       # squares of the last detected move
        self.pending_action = None   # set by a button click, handled in the main loop
        self.status = ["Set up the starting position,", "then press SPACE."]
        if SAVE_FILE.exists():
            self.status.append("(A saved game exists: L / Resume to continue it.)")

    # ----------------------------------------------------------------- events

    def on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and x >= BOARD_PX:  # click in the panel
            self.pending_action = button_at(x - BOARD_PX, y)

    def new_game(self):
        self.board = chess.Board()
        self._wait_for_setup("New game.")
        print("\nNew game. Set up the starting position, then press SPACE.")

    def resume_saved(self):
        try:
            board = load_game()
        except ValueError as err:
            self.status = [str(err)]
            print(err)
            return
        if board is None:
            self.status = ["No saved game yet."]
            return
        self.board = board
        moves = len(board.move_stack)
        self._wait_for_setup(f"Resumed saved game ({moves} half-moves).")
        print(f"\nResumed saved game: {' '.join(move_list_lines(board)) or '(no moves)'}")
        print(board)
        print("Set up this position on the board, then press SPACE.")

    def _wait_for_setup(self, headline):
        self.awaiting_setup = True
        self.reference, self.scores, self.highlight = None, None, set()
        self.status = [headline, "Set up the diagram's position,", "then press SPACE."]

    def retake_reference(self):
        self.reference = take_snapshot(self.cap, self.matrix)
        self.awaiting_setup = False
        self.scores, self.highlight = None, set()
        self.status = [f"Reference taken. {side_to_move(self.board)} to move."]
        print(self.status[0])

    def clock_press(self):
        if self.awaiting_setup or self.reference is None:
            self.retake_reference()
            return
        if self.board.is_game_over():
            self.status = [f"Game over: {self.board.result()}.", "N = new game."]
            return

        snapshot = take_snapshot(self.cap, self.matrix)
        self.scores = square_change_scores(self.reference, snapshot)
        result = match_move(self.board, self.scores)

        if result.move is None:
            # Keep the reference: the next press compares against the last accepted position.
            self.highlight = set()
            self.status = ["No matching move: board not updated.",
                           "Fix the board, then SPACE (or R).",
                           result.reason[:48]]
            print(f"\n{result.reason}")
            print("  Top candidates: " + ", ".join(
                f"{self.board.san(m)} ({mg:.1f})" for m, mg in result.candidates))
            print("  Board not updated. Fix the board and press SPACE again, "
                  "or R to retake the reference.")
            return

        number = self.board.fullmove_number
        dots = "." if self.board.turn == chess.WHITE else "..."
        san = self.board.san(result.move)
        self.board.push(result.move)
        self.reference = snapshot  # the next move is compared against this position
        self.highlight = result.squares
        save_game(self.board)

        print(f"\n{number}{dots} {san}   ({result.move.uci()}, margin {result.margin:.1f})")
        print(self.board)
        if self.board.is_game_over():
            self.status = [f"{san}: game over, {self.board.result()}.", "N = new game."]
            print(f"Game over: {self.board.result()}")
        else:
            check = " Check!" if self.board.is_check() else ""
            self.status = [f"Last: {number}{dots} {san}.{check}", f"{side_to_move(self.board)} to move."]

    # -------------------------------------------------------------- main loop

    def run(self):
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)  # real size: click positions = pixels
        cv2.setMouseCallback(WINDOW, self.on_mouse)
        while True:
            view = warp_frame(read_frame(self.cap), self.matrix)
            if self.scores is not None:
                draw_heatmap(view, self.scores, self.highlight)
            draw_grid(view)
            panel = draw_panel(self.board, self.status, SAVE_FILE.exists())
            cv2.imshow(WINDOW, np.hstack([view, panel]))

            key = cv2.waitKey(1) & 0xFF
            action, self.pending_action = self.pending_action, None
            if key in (ord("q"), 27):  # 27 = Esc
                break
            if key == ord(" "):
                self.clock_press()
            elif key == ord("r"):
                self.retake_reference()
            elif key == ord("n") or action == "new":
                self.new_game()
            elif key == ord("l") or action == "resume":
                self.resume_saved()
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break


def main() -> int:
    try:
        cap, matrix, _ = open_board_camera()
    except RuntimeError as err:
        print(err)
        return 1

    app = ChessBotApp(cap, matrix)
    print("Set up the position, then press SPACE.  (N = new game, L = resume saved, "
          "R = retake reference, Q = quit)")
    try:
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
