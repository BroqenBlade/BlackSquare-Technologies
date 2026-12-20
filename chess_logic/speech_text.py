"""Turn a chess move into a short spoken sentence, e.g. "Knight to F3."

Pure python-chess: no sound here (ui/voice.py does the speaking).

Squares are written with a capital letter ("F3"): text-to-speech voices read a
lone lowercase "a" as the word "a", while "A3" comes out as "A three".
"""

import chess

PIECE_NAMES = {
    chess.PAWN: "Pawn",
    chess.KNIGHT: "Knight",
    chess.BISHOP: "Bishop",
    chess.ROOK: "Rook",
    chess.QUEEN: "Queen",
    chess.KING: "King",
}


def spoken_square(square: chess.Square) -> str:
    return chess.square_name(square).upper()


def _needs_origin(board: chess.Board, move: chess.Move) -> bool:
    """True if another piece of the same kind could also go to the same square
    (e.g. two knights that can both reach d2): then we say where it comes from."""
    piece = board.piece_at(move.from_square)
    for other in board.legal_moves:
        if (other.to_square == move.to_square and other.from_square != move.from_square
                and board.piece_at(other.from_square) == piece):
            return True
    return False


def move_to_speech(board: chess.Board, move: chess.Move) -> str:
    """The sentence for `move`, played in `board`'s current position.

    Examples: "Pawn to E4.", "Bishop takes A3.", "Knight from B1 to D2.",
    "Castles kingside.", "Pawn takes D6, en passant.", "Pawn to E8, promotes to queen.",
    with ", check" or ", checkmate" added when it applies.
    """
    if board.is_castling(move):
        side = "kingside" if board.is_kingside_castling(move) else "queenside"
        text = f"Castles {side}"
    else:
        piece = board.piece_at(move.from_square)
        name = PIECE_NAMES[piece.piece_type]
        origin = f" from {spoken_square(move.from_square)}" if _needs_origin(board, move) else ""
        verb = "takes" if board.is_capture(move) else "to"
        text = f"{name}{origin} {verb} {spoken_square(move.to_square)}"
        if board.is_en_passant(move):
            text += ", en passant"
        if move.promotion:
            text += f", promotes to {PIECE_NAMES[move.promotion].lower()}"

    after = board.copy(stack=False)
    after.push(move)
    if after.is_checkmate():
        text += ", checkmate"
    elif after.is_check():
        text += ", check"
    return text + "."


def game_over_speech(board: chess.Board) -> str | None:
    """A sentence for the end of the game, or None if it isn't over."""
    outcome = board.outcome()
    if outcome is None:
        return None
    if outcome.winner is None:
        reason = outcome.termination.name.replace("_", " ").lower()  # e.g. "stalemate"
        return f"Draw by {reason}."
    return f"Checkmate. {'White' if outcome.winner == chess.WHITE else 'Black'} wins."
