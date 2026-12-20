"""Side panel for the ChessBot window: position diagram, status, move list, buttons.

Drawn with plain OpenCV so the whole interface stays in one window, with no GUI
framework to learn. The panel is a separate image placed to the right of the board view.
"""

from dataclasses import dataclass
from pathlib import Path

import chess
import cv2
import numpy as np

from chess_logic.game_record import board_at_ply

PIECES_DIR = Path(__file__).resolve().parent.parent / "assets" / "pieces"

PANEL_W = 400
PANEL_H = 800

FONT = cv2.FONT_HERSHEY_SIMPLEX
BACKGROUND = (40, 40, 40)
TEXT = (235, 235, 235)
DIM = (140, 140, 140)

# Diagram geometry (panel coordinates).
DIAGRAM_X, DIAGRAM_Y, DIAGRAM_SQ = 50, 20, 36   # 8 x 36 = 288 px wide
LIGHT_SQ, DARK_SQ, LAST_MOVE = (190, 205, 215), (95, 125, 150), (90, 200, 230)

# Move list: two columns of MOVE_ROWS full moves each.
MOVES_Y, MOVE_ROWS, MOVE_LINE_H, MOVE_COL_W = 445, 6, 24, 185
SELECTED = (150, 105, 50)   # background of the selected move in the picker


@dataclass
class Button:
    label: str
    action: str | None   # None: a label drawn like a button, not clickable
    x0: int
    y0: int
    x1: int
    y1: int

    def contains(self, x: int, y: int) -> bool:
        """True if panel coordinates (x, y) are inside the button."""
        return self.x0 <= x <= self.x1 and self.y0 <= y <= self.y1


@dataclass
class MoveToken:
    """A clickable move in the move list."""
    ply: int    # the position AFTER this many half-moves (0 = the start)
    x0: int
    y0: int
    x1: int
    y1: int

    def contains(self, x: int, y: int) -> bool:
        return self.x0 <= x <= self.x1 and self.y0 <= y <= self.y1


def game_buttons(engine_on: bool, human_white: bool, skill: int) -> list[Button]:
    """The buttons in normal game mode (some labels show the current settings)."""
    buttons = []
    if engine_on:
        buttons += [
            Button("-", "skill_down", 10, 592, 60, 624),
            Button(f"Stockfish level {skill}/20  (-/+)", None, 70, 592, 330, 624),
            Button("+", "skill_up", 340, 592, 390, 624),
        ]
    opponent = "Opponent: Stockfish (O)" if engine_on else "Opponent: none (O)"
    side = ("You play White (W)" if human_white else "You play Black (W)") if engine_on \
        else "You play both sides"
    buttons += [
        Button(opponent, "toggle_engine", 10, 632, 195, 664),
        Button(side, "toggle_side" if engine_on else None, 205, 632, 390, 664),
        Button("New game (N)", "new", 10, 668, 195, 700),
        Button("Load position (L)", "load", 205, 668, 390, 700),
        Button("Reset reference (R)", "reset", 10, 704, 195, 736),
        Button("Calibrate (C)", "calibrate", 205, 704, 390, 736),
        Button("Copy FEN (F)", "copy_fen", 10, 740, 130, 772),
        Button("Import FEN (I)", "import_fen", 140, 740, 260, 772),
        Button("Save PGN (P)", "save_pgn", 270, 740, 390, 772),
    ]
    return buttons


# While picking a position to load.
PICKER_BUTTONS = [
    Button("Load (Enter)", "pick_load", 10, 676, 195, 712),
    Button("Cancel (Esc)", "pick_cancel", 205, 676, 390, 712),
]


def _text(img, text, org, scale=0.6, color=TEXT, thickness=1):
    cv2.putText(img, text, org, FONT, scale, color, thickness, cv2.LINE_AA)


def _outlined(img, text, org, scale, color, outline):
    cv2.putText(img, text, org, FONT, scale, outline, 4, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, 2, cv2.LINE_AA)


_piece_cache: dict[str, np.ndarray | None] = {}


def _piece_image(piece: chess.Piece) -> np.ndarray | None:
    """The piece's picture (BGRA, DIAGRAM_SQ x DIAGRAM_SQ), loaded once; None if missing."""
    name = ("w" if piece.color == chess.WHITE else "b") + piece.symbol().upper()  # e.g. "wK"
    if name not in _piece_cache:
        image = cv2.imread(str(PIECES_DIR / f"{name}.png"), cv2.IMREAD_UNCHANGED)
        if image is not None and image.shape[2] == 4:
            # INTER_AREA averages pixels when shrinking: smooth edges, no jagged lines.
            image = cv2.resize(image, (DIAGRAM_SQ, DIAGRAM_SQ), interpolation=cv2.INTER_AREA)
        else:
            image = None
        _piece_cache[name] = image
    return _piece_cache[name]


def _blend(panel: np.ndarray, image: np.ndarray, x: int, y: int) -> None:
    """Draw a BGRA image onto the panel, using its alpha channel as transparency."""
    h, w = image.shape[:2]
    roi = panel[y:y + h, x:x + w].astype(np.float32)
    alpha = image[:, :, 3:4].astype(np.float32) / 255.0  # 0 = transparent, 1 = opaque
    panel[y:y + h, x:x + w] = (alpha * image[:, :, :3] + (1 - alpha) * roi).astype(np.uint8)


def _draw_diagram(panel: np.ndarray, board: chess.Board) -> None:
    """The current position, White's view (a1 bottom-left), with piece pictures
    from assets/pieces (see CREDITS.md there)."""
    last = board.move_stack[-1] if board.move_stack else None
    for square in chess.SQUARES:
        file_index, rank_index = chess.square_file(square), chess.square_rank(square)
        x = DIAGRAM_X + file_index * DIAGRAM_SQ
        y = DIAGRAM_Y + (7 - rank_index) * DIAGRAM_SQ
        color = LIGHT_SQ if (file_index + rank_index) % 2 == 1 else DARK_SQ
        if last and square in (last.from_square, last.to_square):
            color = LAST_MOVE
        cv2.rectangle(panel, (x, y), (x + DIAGRAM_SQ - 1, y + DIAGRAM_SQ - 1), color, -1)

        piece = board.piece_at(square)
        if piece:
            image = _piece_image(piece)
            if image is not None:
                _blend(panel, image, x, y)
            else:  # images missing: fall back to letters
                letter = piece.symbol().upper()
                if piece.color == chess.WHITE:
                    _outlined(panel, letter, (x + 9, y + 27), 0.8, (255, 255, 255), (0, 0, 0))
                else:
                    _outlined(panel, letter, (x + 9, y + 27), 0.8, (0, 0, 0), (255, 255, 255))

    bottom = DIAGRAM_Y + 8 * DIAGRAM_SQ
    for i in range(8):
        _text(panel, "abcdefgh"[i], (DIAGRAM_X + i * DIAGRAM_SQ + 13, bottom + 18), 0.5, DIM)
        _text(panel, str(8 - i), (DIAGRAM_X - 18, DIAGRAM_Y + i * DIAGRAM_SQ + 24), 0.5, DIM)


def _move_entries(board: chess.Board):
    """(line, number prefix or None, SAN, ply) for every half-move of the game."""
    replay = board.root()
    entries, line = [], -1
    for i, move in enumerate(board.move_stack):
        san = replay.san(move)
        prefix = None
        if replay.turn == chess.WHITE or line == -1:
            line += 1
            dots = "." if replay.turn == chess.WHITE else "..."
            prefix = f"{replay.fullmove_number}{dots}"
        entries.append((line, prefix, san, i + 1))
        replay.push(move)
    return entries, line + 1


def _token(panel, text, x, y, ply, selected, color=TEXT) -> MoveToken:
    (w, _), _ = cv2.getTextSize(text, FONT, 0.55, 1)
    token = MoveToken(ply, x - 3, y - 17, x + w + 3, y + 6)
    if selected:
        cv2.rectangle(panel, (token.x0, token.y0), (token.x1, token.y1), SELECTED, -1)
    _text(panel, text, (x, y), 0.55, color)
    return token


def _draw_moves(panel: np.ndarray, board: chess.Board, selected_ply: int | None) -> list[MoveToken]:
    """Draw the move list; return the clickable moves."""
    _text(panel, "Moves", (15, MOVES_Y - 15), 0.65, TEXT, 2)
    tokens = []
    if selected_ply is not None:  # picker: "start" lets you go back to before move 1
        tokens.append(_token(panel, "start", 100, MOVES_Y - 15, 0, selected_ply == 0, DIM))

    entries, line_count = _move_entries(board)
    if not entries:
        _text(panel, "(no moves yet)", (15, MOVES_Y + 15), 0.55, DIM)
        return tokens

    # Long game: show the latest moves, or the selected one in the picker.
    visible = 2 * MOVE_ROWS
    first_line = max(0, line_count - visible)
    if selected_ply:
        selected_line = entries[selected_ply - 1][0]
        first_line = min(first_line, selected_line)
    if first_line:
        _text(panel, f"(+{first_line} earlier)", (240, MOVES_Y - 15), 0.5, DIM)

    cursor = {}  # line -> x where its next move goes
    for line, prefix, san, ply in entries:
        if not first_line <= line < first_line + visible:
            continue
        col, row = divmod(line - first_line, MOVE_ROWS)
        y = MOVES_Y + 15 + row * MOVE_LINE_H
        if prefix:
            x = 15 + col * MOVE_COL_W
            _text(panel, prefix, (x, y), 0.55, DIM)
            (w, _), _ = cv2.getTextSize(prefix, FONT, 0.55, 1)
            cursor[line] = x + w + 6
        token = _token(panel, san, cursor[line], y, ply, ply == selected_ply)
        tokens.append(token)
        cursor[line] = token.x1 + 8
    return tokens


def _draw_buttons(panel: np.ndarray, buttons: list[Button]) -> None:
    for button in buttons:
        clickable = button.action is not None
        fill = (90, 90, 90) if clickable else (55, 55, 55)
        cv2.rectangle(panel, (button.x0, button.y0), (button.x1, button.y1), fill, -1)
        if clickable:
            cv2.rectangle(panel, (button.x0, button.y0), (button.x1, button.y1), (150, 150, 150), 1)
        scale = 0.7 if button.label in ("-", "+") else 0.5
        (w, h), _ = cv2.getTextSize(button.label, FONT, scale, 1)
        org = ((button.x0 + button.x1 - w) // 2, (button.y0 + button.y1 + h) // 2)
        _text(panel, button.label, org, scale, TEXT, 2 if scale > 0.5 else 1)


def draw_panel(board: chess.Board, status: list[str], buttons: list[Button],
               selected_ply: int | None = None,
               big_headline: bool = False) -> tuple[np.ndarray, list[MoveToken]]:
    """Build the panel image (PANEL_H x PANEL_W). Returns (image, clickable moves).

    selected_ply: in the position picker, the half-move whose position is previewed
    in the diagram and highlighted in the move list. None in normal game mode.
    big_headline: draw the first status line large (e.g. "Stockfish plays: Nf3").
    """
    panel = np.full((PANEL_H, PANEL_W, 3), BACKGROUND, np.uint8)
    shown = board if selected_ply is None else board_at_ply(board, selected_ply)
    _draw_diagram(panel, shown)
    for i, line in enumerate(status[:3]):
        if i == 0 and big_headline:
            _text(panel, line, (15, 362), 0.8, (90, 200, 230), 2)
        else:
            y = 360 + 24 * i + (6 if big_headline else 0)
            _text(panel, line, (15, y), 0.55, TEXT if i == 0 else DIM, 2 if i == 0 else 1)
    tokens = _draw_moves(panel, board, selected_ply)
    _draw_buttons(panel, buttons)
    return panel, tokens


def button_at(buttons: list[Button], x: int, y: int) -> str | None:
    """The action of the button at panel coordinates (x, y), or None."""
    for button in buttons:
        if button.contains(x, y):
            return button.action
    return None


def token_at(tokens: list[MoveToken], x: int, y: int) -> int | None:
    """The ply of the move clicked at panel coordinates (x, y), or None."""
    for token in tokens:
        if token.contains(x, y):
            return token.ply
    return None
