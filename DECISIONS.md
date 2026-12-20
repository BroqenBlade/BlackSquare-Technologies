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

---

## D3 — Play against Stockfish; the engine speaks, the human moves its pieces

**Date:** 2026-12-19
**Status:** Accepted

**Decision**
- The opponent is Stockfish (19), driven over UCI through python-chess. Its strength is
  adjustable during the game: Skill Level 0–20 (default 10), about 1 second per move.
- Until the robot arm exists, the human plays the engine's moves for it: the program
  says the move aloud (offline Windows voices via pyttsx3, short sentences like
  "Knight to F3.") and shows it in the panel. The human then plays Stockfish's move
  AND their own next move, and presses SPACE once — like a chess clock, only after
  their own move. Nothing is watched live: the program compares that single still
  snapshot with the previous one. It knows Stockfish's move, so it only has to find
  the human's reply (candidates: Stockfish's move + each legal reply, or Stockfish's
  move alone). If Stockfish's move isn't seen, nothing is applied.
- Undo (U) reverts the last SPACE press: both moves if it contained both, and
  Stockfish's move is then announced again.
- The player picks White or Black; the panel diagram always stays in White's view.
- The engine binary is not committed: `engines/README.md` explains how to get it.

**Why**
- This tests the full loop — perception, decision, communicating the move — before any
  mechanical work. Later, the robot arm replaces "the human plays the engine's move",
  and the expected-move check becomes the verification of the robot's move.

**Consequences / open points**
- The engine's side can't deviate from its move (switch the opponent off with O for that).
- Promotion is still always to a queen.

---

## D4 — Moves are matched by predicted-vs-observed change (supersedes D2's scoring)

**Date:** 2026-12-20
**Status:** Accepted

**Decision**
- Each candidate (one legal move, or Stockfish's move + one legal reply) is played out in
  full; its final position is compared with the reference position to predict which
  squares should look different and which the same. A square counts as changed when
  its occupant's *colour* changes (empty / white / black): a white piece replaced by
  another white piece (recapture on the same square) should look unchanged.
- error = predicted changes that didn't happen + changes the candidate can't explain,
  both measured on a 0-1 "how much did it change" scale (`change_levels`). Lowest error
  wins; a candidate is dropped if a square it must change is below the noise threshold.
- The noise threshold adapts to the board (median + 4 robust std-devs, minimum 10).
- Ambiguous only if the runner-up's error is within `AMBIGUITY_MARGIN` (0.5 squares).
  The top 3 candidates and their errors are printed at every SPACE press.
- D2's other rules are unchanged (low-confidence warning, U to undo, auto-queen).

**Why**
- The old score was a sum of change scores over the candidate's squares: unexplained
  changes cost nothing, so "d4-d5" (explaining d5 only) nearly tied the real fxe4
  after Stockfish's dxe4, and same-colour recaptures were required to look changed.

**Open points**
- A per-square empty/white/black classifier (to tell "piece left" from "piece arrived")
  would add a second signal; not built yet.

---

## D5 — Stockfish's move is certain; occupancy classifier; SPACE always means a reply

**Date:** 2026-12-20
**Status:** Accepted (supersedes parts of D3 and D4)

**Decision**
- **Stockfish's move goes onto the board when it is announced** (move list, diagram,
  saved game). It is never a hypothesis during detection. The reference snapshot is still
  the position *before* it (`reference_board()` = the game without that pending move).
- **SPACE always means "I played a reply".** The candidates are exactly the legal replies
  after Stockfish's move. There is no "no reply" / "only Stockfish's move" outcome; if no
  reply fits, nothing is applied, Stockfish's move stays, and only the reply is pending.
  (Only exception: if Stockfish's move ends the game there is no reply, and SPACE
  confirms it.)
- **Occupancy classifier** (`vision/occupancy.py`): every square is classified empty /
  white / black with a confidence. It learns from positions known for sure (the
  reference after setup, and every confidently detected move): the empty appearance of
  each square known to be empty, plus the average colour of white and of black pieces.
  A square never seen empty falls back to the same-shade average, trusted less.
  Lighting is the median brightness ratio against the last learned snapshot, plus the
  local gain used for the change scores. Nothing is configured by hand.
- **Scoring** (`vision/move_detector.py`): each candidate's final position (reference +
  Stockfish's move + the reply) is compared per square with (a) the change scores and
  (b) the classifier. Colour changes must look changed ("missed" otherwise); untouched
  squares must look unchanged ("unexplained"); a square where a piece was swapped for
  one of the same colour is neutral (a recapture changes it a little or a lot);
  the final occupant must match the classifier, weighted by its confidence
  ("occupancy"). The per-square breakdown of the top two candidates is printed
  when a move is ambiguous or low-confidence.
- **Undo (U)** reverts the last SPACE press, i.e. your reply, and takes back a pending
  Stockfish move; the earlier Stockfish move is then announced again.
- The "press again to confirm" step on New game and Import FEN is removed: one press acts.

**Why**
- Real games: `...dxe4 fxe4`, `...Nxd5 Nxd5` and `...Bxc3 bxc3` were "Ambiguous". After
  `...Bxc3`, b2-b4 is legal but b4 is empty: "bishop left b4" and "pawn arrived on b4"
  both look like a big change. Only knowing what stands on b4 rules it out.

**Open points**
- The classifier is tested on synthetic images only; its thresholds (`SIGMA_MIN`,
  `SCATTER_FACTOR`, `MIN_SEPARATION` in `vision/occupancy.py`) are unverified on the real
  camera and board. White pieces on light squares (and black on dark) are the hard case.
- The model is reset whenever the whole position is replaced (new game, load, FEN).

---

## D6 — Loading a position (or resetting the reference) never leaves a pending bot move

**Date:** 2026-12-20
**Status:** Accepted (refines D5)

**Decision**
- **One reset path.** New game, Load position and Import FEN all go through
  `ChessBotApp._load_position(board, headline)`, which replaces the game and drops all
  detection state: pending Stockfish move (and its notation/speech), thinking, undo data,
  reference snapshot, heatmap/highlight, what the occupancy classifier learned, last
  detection info. The board may keep its move history (display, picker) but detection
  never rebuilds anything from it: the side to move is `board.turn`.
- **Load position on the current position is a real load.** It used to return early
  ("nothing changed") and kept Stockfish's move pending. Setting the table to the diagram
  after Stockfish's move is exactly that case.
- **Reset reference (R) decides which position the table shows** when Stockfish's move is
  pending: before it (you haven't played it yet: it stays pending) or after it (it matches
  the diagram: nothing pending, it stays in the move list). Decided by the occupancy
  classifier, and "after" (the diagram) wins ties or when no classifier is trained yet.
- **Every SPACE logs its mode** (single-ply or two-ply) and the position the reference is
  assumed to show (`last_detection`).
- **Safety net:** if two-ply detection fails and neither square of Stockfish's move shows
  any change, the reference already contains it: one-move detection is run from the
  position that includes it. It only applies if that finds a move, so a SPACE with nothing
  played still fails and keeps Stockfish's move pending.

**Why**
- After a failed detection, the table was set to the position after ...Rd8 and Kf1 was
  played: the app kept searching "Rd8 + reply" against a reference that already had Rd8.

---

## D7 — Auto-calibration: exact 7x7 grid, image variants, partial grids, live search

**Date:** 2026-12-20
**Status:** Accepted

**Decision**
- Ask OpenCV for exactly the 7x7 inner-corner grid (no `CALIB_CB_LARGER`), on several
  versions of the image (plain, contrast-stretched, half size, CLAHE).
- If the full grid isn't visible, accept a partial grid and place it in the board by how
  well the 64 squares alternate light/dark; slide a hypothesis by one square if that alternates
  better; verify all 49 predicted corners and refit with RANSAC.
- Never guess: unreadable frames raise an error (checked on glare, hands, blank and
  noise frames). Orientation falls back to the saved calibration when no pieces can tell.
- The calibration screen warms the camera up, searches continuously on a background
  thread, and offers a result only after three agreeing detections.

**Why**
- On frames framed like the real set-up (board filling the image, white border), the
  old "largest grid" mode found the board only half the time, and the first frames of a
  webcam (dark/blurry) made the single attempt at start-up fail.

**Open points**
- Verified on synthetic frames only. If it still fails on the real camera, press D on
  the calibration screen and look at `calibration_failures/`.
