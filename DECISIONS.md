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
