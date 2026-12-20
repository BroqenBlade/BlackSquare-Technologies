# Chess engine

ChessBot plays against [Stockfish](https://stockfishchess.org), a free, open-source
(GPL-3.0) chess engine. The program itself isn't in the repository (about 80 MB);
download it once:

1. Go to https://stockfishchess.org/download/ (or the GitHub releases of
   official-stockfish/Stockfish) and download the Windows x86-64 build.
   We use Stockfish 19 (`stockfish-windows-x86-64-universal.zip`).
2. From the zip, copy `stockfish-windows-x86-64-universal.exe` to this folder and
   rename it to `stockfish.exe`.

Elsewhere, or for another engine: set the environment variable `STOCKFISH_PATH` to the
engine's path. Any UCI engine works (see `chess_logic/engine.py`).
Without an engine, ChessBot still runs: you play both sides.
