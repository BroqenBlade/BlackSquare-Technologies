# Decisions

Record of established project decisions. Newest at the bottom. Each entry says what was
decided, why, and what it does *not* settle.

---

## D1 — Vision detects moves by occupancy change, triggered by a clock press

**Date:** 2026-12-19
**Status:** Accepted

**Decision**
- The vision system does **not** classify pieces by type or colour.
- It only determines whether each of the 64 squares is **occupied or empty**.
- It captures the board **before** and **after** a chess-clock press and compares the two
  occupancy maps. The squares that changed, combined with the known game state in
  `python-chess` (legal moves from the current position), identify the move played.
- For now the clock is **simulated with the spacebar**.

**Why**
- Occupancy (empty vs. occupied) is far easier and more robust to detect than piece
  identity, especially under changing light and shadows.
- Since the game starts from a known position and every move is checked against the legal
  move list, piece identity can be tracked in software instead of seen by the camera.
- The clock press gives a clear moment when the human's move is complete, so the system
  never analyses a board with a hand over it.

**Consequences / open points**
- Replaces the "classify pieces by type and colour" task in the overview (section 3.1).
- Special moves change more than two squares (castling: 4, en passant: 3) and must be
  matched against legal moves. Promotion changes only two squares, so the promoted piece
  must be asked for or assumed (e.g. queen) — to be decided.
- The system needs a known starting position and must stay in sync; recovering from a
  desync (e.g. a knocked-over piece) is not solved yet.
- A real physical clock (and how it signals the computer) is not chosen.

---

## D2 — Move matching applies the most likely legal move; U undoes it

**Date:** 2026-12-19
**Status:** Accepted

**Decision**
- After a clock press, every legal move is scored from the change scores of the squares
  it involves (from, to, plus the rook for castling and the captured pawn for en
  passant). A move qualifies only if all of its squares changed above a noise level.
- The best-scoring move is applied if it is clearly ahead of the runner-up. It is
  rejected only when no legal move fits, or when the top two are close (both are shown).
- Changes on unrelated squares (e.g. lighting noise) don't cause a rejection; they make
  the result "low confidence": the move is applied with a warning, and **U** undoes it.
- Promotion is always to a queen for now.
- Tuning values are the constants at the top of `vision/move_detector.py`.

**Why**
- The first version refused any move when an unrelated square changed even slightly
  (a real Bf8xa3 was rejected because of noise on h1). Rejections interrupt the game
  more than an occasional wrong move that can be undone in one key press.

**Consequences / open points**
- A wrong low-confidence move can be applied; the player must notice the warning.
- Change scores are now corrected for local lighting changes (gain estimated from the
  surrounding squares), which removes most noise caused by light drifting or shadows.
