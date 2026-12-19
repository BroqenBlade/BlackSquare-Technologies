"""Side panel for the ChessBot window: position diagram, status, move list, buttons.

Drawn with plain OpenCV so the whole interface stays in one window, with no GUI
framework to learn. The panel is a separate image placed to the right of the board view.
"""

from dataclasses import dataclass

import chess
import cv2
import numpy as np

from chess_logic.game_record import move_list_lines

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
MOVES_Y, MOVE_ROWS, MOVE_LINE_H, MOVE_COL_W = 445, 11, 24, 185


@dataclass
class Button:
    label: str
    action: str
    x0: int
    y0: int
    x1: int
    y1: int

    def contains(self, x: int, y: int) -> bool:
        """True if panel coordinates (x, y) are inside the button."""
        return self.x0 <= x <= self.x1 and self.y0 <= y <= self.y1


BUTTONS = [
    Button("New game (N)", "new", 15, 735, 192, 785),
    Button("Resume saved (L)", "resume", 208, 735, 385, 785),
]


def _text(img, text, org, scale=0.6, color=TEXT, thickness=1):
    cv2.putText(img, text, org, FONT, scale, color, thickness, cv2.LINE_AA)


def _outlined(img, text, org, scale, color, outline):
    cv2.putText(img, text, org, FONT, scale, outline, 4, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, 2, cv2.LINE_AA)


def _draw_diagram(panel: np.ndarray, board: chess.Board) -> None:
    """The current position, White's view (a1 bottom-left), pieces as letters.

    Letters: K king, Q queen, R rook, B bishop, N knight, P pawn.
    White pieces are white letters, black pieces are black letters.
    """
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
            letter = piece.symbol().upper()
            if piece.color == chess.WHITE:
                _outlined(panel, letter, (x + 9, y + 27), 0.8, (255, 255, 255), (0, 0, 0))
            else:
                _outlined(panel, letter, (x + 9, y + 27), 0.8, (0, 0, 0), (255, 255, 255))

    bottom = DIAGRAM_Y + 8 * DIAGRAM_SQ
    for i in range(8):
        _text(panel, "abcdefgh"[i], (DIAGRAM_X + i * DIAGRAM_SQ + 13, bottom + 18), 0.5, DIM)
        _text(panel, str(8 - i), (DIAGRAM_X - 18, DIAGRAM_Y + i * DIAGRAM_SQ + 24), 0.5, DIM)


def _draw_moves(panel: np.ndarray, board: chess.Board) -> None:
    lines = move_list_lines(board)
    _text(panel, "Moves", (15, MOVES_Y - 15), 0.65, TEXT, 2)
    if not lines:
        _text(panel, "(no moves yet)", (15, MOVES_Y + 15), 0.55, DIM)
        return

    visible = 2 * MOVE_ROWS
    hidden = max(0, len(lines) - visible)
    if hidden:
        # Long game: keep the latest moves visible. The full list is in saved_game.pgn.
        lines = lines[hidden:]
        _text(panel, f"(+{hidden} earlier)", (120, MOVES_Y - 15), 0.5, DIM)
    for i, line in enumerate(lines):
        col, row = divmod(i, MOVE_ROWS)
        _text(panel, line, (15 + col * MOVE_COL_W, MOVES_Y + 15 + row * MOVE_LINE_H), 0.55)


def _draw_buttons(panel: np.ndarray, resume_available: bool) -> None:
    for button in BUTTONS:
        enabled = button.action != "resume" or resume_available
        fill = (90, 90, 90) if enabled else (60, 60, 60)
        cv2.rectangle(panel, (button.x0, button.y0), (button.x1, button.y1), fill, -1)
        cv2.rectangle(panel, (button.x0, button.y0), (button.x1, button.y1), (150, 150, 150), 1)
        (w, h), _ = cv2.getTextSize(button.label, FONT, 0.55, 1)
        org = ((button.x0 + button.x1 - w) // 2, (button.y0 + button.y1 + h) // 2)
        _text(panel, button.label, org, 0.55, TEXT if enabled else DIM)


def draw_panel(board: chess.Board, status: list[str], resume_available: bool) -> np.ndarray:
    """Build the full panel image (PANEL_H x PANEL_W)."""
    panel = np.full((PANEL_H, PANEL_W, 3), BACKGROUND, np.uint8)
    _draw_diagram(panel, board)
    for i, line in enumerate(status[:3]):
        _text(panel, line, (15, 360 + 24 * i), 0.55, TEXT if i == 0 else DIM, 2 if i == 0 else 1)
    _draw_moves(panel, board)
    _draw_buttons(panel, resume_available)
    return panel


def button_at(x: int, y: int) -> str | None:
    """The action of the button at panel coordinates (x, y), or None."""
    for button in BUTTONS:
        if button.contains(x, y):
            return button.action
    return None
