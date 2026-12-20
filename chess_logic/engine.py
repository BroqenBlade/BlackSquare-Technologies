"""Stockfish (or any UCI chess engine), seen from the rest of the program.

UCI ("Universal Chess Interface") is the text protocol chess programs use to talk
to engines: we send the position, the engine answers with its move. python-chess
does the protocol for us (chess.engine); this module only adds finding the engine,
its strength setting, and thinking in the background so the camera view keeps
running while the engine thinks.

Nothing here knows about the camera, the robot or the voice.
"""

import os
import shutil
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import chess
import chess.engine

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATH = PROJECT_ROOT / "engines" / "stockfish.exe"

MIN_SKILL, MAX_SKILL = 0, 20   # Stockfish's "Skill Level" option
DEFAULT_SKILL = 10             # 20 = full strength (unbeatable); lower levels make mistakes on purpose
THINK_SECONDS = 1.0            # time per move


class EngineNotFound(Exception):
    pass


def find_engine_path() -> Path:
    """Where the engine is: the STOCKFISH_PATH environment variable if set (so each
    collaborator can point to their own copy), else engines/stockfish.exe in the
    project, else a `stockfish` program on the PATH."""
    candidates = []
    if os.environ.get("STOCKFISH_PATH"):
        candidates.append(Path(os.environ["STOCKFISH_PATH"]))
    candidates.append(DEFAULT_PATH)
    on_path = shutil.which("stockfish")
    if on_path:
        candidates.append(Path(on_path))
    for path in candidates:
        if path.is_file():
            return path
    raise EngineNotFound(
        "Stockfish not found. Put it at engines/stockfish.exe (download from "
        "stockfishchess.org) or set the STOCKFISH_PATH environment variable.")


class ChessEngine:
    """A running engine with a strength setting. Call close() when done."""

    def __init__(self, path: Path | None = None, skill: int = DEFAULT_SKILL,
                 think_seconds: float = THINK_SECONDS):
        self.path = path or find_engine_path()
        self.think_seconds = think_seconds
        self._engine = chess.engine.SimpleEngine.popen_uci(str(self.path))
        self.name = self._engine.id.get("name", self.path.name)
        # One background thread: the engine handles one question at a time.
        self._worker = ThreadPoolExecutor(max_workers=1)
        self.skill = DEFAULT_SKILL
        self.set_skill(skill)

    def set_skill(self, skill: int) -> int:
        """Set the strength (clamped to 0-20). Returns the level actually set."""
        self.skill = max(MIN_SKILL, min(MAX_SKILL, skill))
        if "Skill Level" in self._engine.options:
            self._engine.configure({"Skill Level": self.skill})
        return self.skill

    def best_move(self, board: chess.Board) -> chess.Move:
        """The engine's move in this position (blocks for about think_seconds)."""
        result = self._engine.play(board, chess.engine.Limit(time=self.think_seconds))
        return result.move

    def think(self, board: chess.Board) -> Future:
        """Start thinking in the background. future.result() is the move.

        The board is copied, so the caller can keep changing its own board.
        """
        return self._worker.submit(self.best_move, board.copy())

    def close(self) -> None:
        self._worker.shutdown(wait=True)
        try:
            self._engine.quit()
        except chess.engine.EngineTerminatedError:
            pass
