"""Game record: the move list in chess notation, and saving/loading the game.

Pure python-chess: nothing here knows about the camera or the robot.

The game is saved as PGN (Portable Game Notation), the standard text format for
chess games. It can be opened in any chess program, e.g. pasted into lichess.org's
analysis board.
"""

from datetime import date
from pathlib import Path

import chess
import chess.pgn

SAVE_FILE = Path(__file__).resolve().parent.parent / "saved_game.pgn"


def move_list_lines(board: chess.Board) -> list[str]:
    """The game so far in standard algebraic notation, one full move per line.

    Example: ["1. e4 e5", "2. Nf3 Nc6", "3. Bb5"].
    If the game started with Black to move, the first line is like "1... e5".
    """
    replay = board.root()  # the position the game started from, without its moves
    lines: list[str] = []
    for move in board.move_stack:
        san = replay.san(move)  # SAN depends on the position, so replay move by move
        if replay.turn == chess.WHITE:
            lines.append(f"{replay.fullmove_number}. {san}")
        elif not lines:
            lines.append(f"{replay.fullmove_number}... {san}")
        else:
            lines[-1] += f" {san}"
        replay.push(move)
    return lines


def save_game(board: chess.Board, path: Path = SAVE_FILE) -> None:
    """Write the game (starting position and all moves) to a PGN file."""
    game = chess.pgn.Game.from_board(board)
    game.headers["Event"] = "ChessBot test game"
    game.headers["Date"] = date.today().strftime("%Y.%m.%d")
    path.write_text(str(game) + "\n", encoding="utf-8")


def load_game(path: Path = SAVE_FILE) -> chess.Board | None:
    """Read a PGN file back into a board with its full move history.

    Returns None if there is no saved game. Raises ValueError if the file can't be read.
    """
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as f:
        game = chess.pgn.read_game(f)
    if game is None or game.errors:
        raise ValueError(f"{path.name} is not a valid PGN game.")
    board = game.board()  # starting position (standard, or a FEN from the headers)
    for move in game.mainline_moves():
        board.push(move)
    return board
