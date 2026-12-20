# ChessBot — BlackSquare Technologies

Personal engineering/robotics project: a robot that plays chess against a human on a
**physical** board. Camera observes the board → vision reconstructs the position →
`python-chess` + a UCI engine picks a move → squares are mapped to physical coordinates →
inverse kinematics gives joint angles → the arm picks and places the piece → the camera
verifies the result. Repeat until the game ends.

Full background: `overview.md.txt`. Recorded decisions: `DECISIONS.md` (these override
the overview where they differ).

## Subsystems (keep them modular and independent)

- **vision/** — OpenCV. Board detection, square mapping, occupancy detection.
- **chess_logic/** — `python-chess`. Board state, game management, engine (UCI; engine not chosen).
- **robotics/** — kinematics (two-link planar IK studied as a learning model), motion planning.
- **hardware/** — motor control, microcontroller communication (Arduino considered, not chosen).
- **simulation/** — Matplotlib arm visualization.
- **tests/**

Key rule: the chess logic knows nothing about the robot; IK takes a target position and
returns joint angles without knowing where the target came from.

The folder layout above is a *proposal* from the overview; create folders as they are needed.

## Status

Phase 1 (software foundations). Decided: Python, OpenCV, python-chess, NumPy, Matplotlib,
Git, Stockfish (engine). **Not finalized:** camera, mounting, motors, microcontroller,
mechanical design, number of joints, end effector.

## Environment

- Windows, Python 3.12, virtualenv in `.venv/` (not committed).
- Activate: `.venv\Scripts\Activate.ps1` (PowerShell) — dependencies in `requirements.txt`.
- One-click start: double-click `ChessBot.bat` (runs `main.py` with the venv's Python).
- Run scripts from the project root; vision scripts as modules so package imports work:
  `python main.py` (starts with the calibration screen: automatic, M = manual, K = keep saved).
  Standalone: `python -m vision.calibrate [--manual]`, `python -m vision.board_view`.
- Tests: `python -m unittest -v` (standard-library `unittest`, no camera needed).
- `calibration.json` (board corners in camera pixels) is per-setup and git-ignored.
- `saved_game.pgn` is autosaved by `main.py` after every detected move (git-ignored).
- Code map: `vision/` camera, calibration (auto + manual), warp, move detection · `chess_logic/` notation, save/load, engine, move-to-speech ·
  `ui/` OpenCV side panel, voice · `main.py` game loop wiring them together.
- Full game export: **P** (or the button) writes the whole game to a new `games/game_<date>_<time>.pgn` (git-ignored; players, date, result, custom start FEN included; `chess_logic/game_record.py: save_pgn`). `saved_game.pgn` stays the overwritten autosave.
- Custom games: **I** (or the button) imports a FEN from the clipboard, **F** copies the current position's FEN (`chess_logic/game_record.py: board_from_fen`, `ui/clipboard.py`).
- Only one program can use the webcam at a time: close the others before running one.
- Opponent: Stockfish at `engines/stockfish.exe` (git-ignored; see `engines/README.md`, or set `STOCKFISH_PATH`). Voice: pyttsx3 (`ui/voice.py`). See DECISIONS D3.
- Move-detection tuning values: constants at the top of `vision/move_detector.py` (see DECISIONS D2, D4, D5); what stands on each square (empty/white/black) is learned by `vision/occupancy.py`. Stockfish's announced move is already on the board; SPACE always means a reply was played (D5).

## Instructions for the AI

1. **Continuity** — use the overview and DECISIONS.md as baseline; keep established
   decisions, proposals and open questions clearly distinct.
2. **Explain** — this is a learning project; explain the reasoning behind math and code,
   don't hand over unexplained code.
3. **Incremental** — break problems into small, independently testable steps.
4. **Simple** — straightforward, debuggable implementations; no elaborate frameworks
   without a clear benefit.
5. **Separation** — keep vision, chess logic, kinematics, motion planning and hardware
   control modular.
6. **Practical engineering** — account for physical dimensions, actuator limits,
   tolerances, calibration, collisions, real-world reliability.
7. **Functional code** — internally consistent, dependencies explained, say where each
   file belongs.
8. **State assumptions** — never present an unverified hardware choice, mechanical
   configuration or architecture as a decision.
9. **Collaboration** — consider Git workflow, organization, docs and tests.
10. **Whole system** — solutions should move toward the full autonomous robot.
