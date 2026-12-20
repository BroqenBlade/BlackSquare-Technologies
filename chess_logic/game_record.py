"""Game record: the move list in chess notation, and saving/loading the game.

Pure python-chess: nothing here knows about the camera or the robot.

The game is saved as PGN (Portable Game Notation), the standard text format for
chess games. It can be opened in any chess program, e.g. pasted into lichess.org's
analysis board.
"""

from datetime import date, datetime
from pathlib import Path

import chess
import chess.pgn

SAVE_FILE = Path(__file__).resolve().parent.parent / "saved_game.pgn"
GAMES_DIR = Path(__file__).resolve().parent.parent / "games"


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


def board_at_ply(board: chess.Board, ply: int) -> chess.Board:
    """The game as it was after its first `ply` half-moves (0 = the starting position).

    The returned board keeps the history up to that point, so the game can continue
    from there (and be saved, undone, etc.); the later moves are dropped.
    """
    if not 0 <= ply <= len(board.move_stack):
        raise ValueError(f"ply must be between 0 and {len(board.move_stack)}, got {ply}")
    earlier = board.root()
    for move in board.move_stack[:ply]:
        earlier.push(move)
    return earlier


def ply_label(board: chess.Board, ply: int) -> str:
    """How to name the position after `ply` half-moves, e.g. '5... b5' or 'the start'."""
    if ply == 0:
        return "the start"
    before = board_at_ply(board, ply - 1)
    dots = "." if before.turn == chess.WHITE else "..."
    return f"{before.fullmove_number}{dots} {before.san(board.move_stack[ply - 1])}"


def board_from_fen(text: str) -> chess.Board:
    """A game starting from the FEN in `text` (e.g. pasted from lichess or chess.com).

    FEN (Forsyth-Edwards Notation) is one line of text describing a position: pieces,
    side to move, castling rights, en passant square, move counters. Raises ValueError
    with a readable message if the text isn't a FEN or the position is impossible.

    Forgiving about how it was copied: surrounding spaces, quotes, a leading "FEN:" and
    line breaks are ignored; a bare piece-placement part means White to move, no
    castling. Castling rights without the matching rook are dropped quietly. The
    returned board has no moves: the position is the start of the game.
    """
    cleaned = " ".join(text.replace('"', " ").replace("'", " ").split())
    if cleaned.lower().startswith("fen:"):
        cleaned = cleaned[4:].strip()
    if not cleaned:
        raise ValueError("the text is empty")
    try:
        board = chess.Board(cleaned)
    except ValueError as err:
        raise ValueError(f"not a FEN ({err})") from None

    problems = board.status() & ~chess.STATUS_BAD_CASTLING_RIGHTS
    if problems:
        names = [flag.name.replace("_", " ").lower() for flag in chess.Status if flag & problems]
        raise ValueError("impossible position: " + ", ".join(names))
    board.castling_rights = board.clean_castling_rights()
    return board


def game_to_pgn(board: chess.Board, white: str = "?", black: str = "?",
                when: datetime | None = None) -> str:
    """The whole game as PGN text: headers (players, date, result) and every move.

    Result is "1-0", "0-1" or "1/2-1/2" once the game is over, "*" while it isn't.
    A game that started from a custom position (a FEN) carries it in the FEN/SetUp
    headers, so any chess program replays it correctly.
    """
    game = chess.pgn.Game.from_board(board)
    game.headers["Event"] = "ChessBot game"
    game.headers["Site"] = "ChessBot"
    game.headers["Date"] = (when or datetime.now()).strftime("%Y.%m.%d")
    game.headers["White"], game.headers["Black"] = white, black
    return str(game) + "\n"


def save_pgn(board: chess.Board, white: str = "?", black: str = "?",
             folder: Path = GAMES_DIR, when: datetime | None = None) -> Path:
    """Save the whole game as its own PGN file in `folder` and return the path.

    The name holds the date and time (games/game_2026-12-20_153012.pgn), so a game never
    overwrites another one; two saves within the same second get _2, _3...
    """
    when = when or datetime.now()
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"game_{when:%Y-%m-%d_%H%M%S}"
    path, n = folder / f"{stem}.pgn", 1
    while path.exists():
        n += 1
        path = folder / f"{stem}_{n}.pgn"
    path.write_text(game_to_pgn(board, white, black, when), encoding="utf-8")
    return path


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
