# How the automatic calibration works

Code: `vision/auto_calibrate.py`. Screen: `vision/calibrate.py` (also shown by `main.py`
at start-up and with C). Manual clicking is still available with M.

The goal is the same as manual calibration: the camera-pixel positions of the outer
corners of a1, h1, h8 and a8. Those 4 points define the perspective warp
(see `perspective_warp.md`).

## 1. Find the grid, not the edge

The obvious approach, finding the board's outline, works badly on a real board: the
outer edge of the playing area is often weak (on our board, white squares touch a
white border on a white table), and the edge may even be cut off by the image.

Instead we look for the **inner corners**: the 7×7 = 49 points where four squares meet.
Each one is a strong "X" of light and dark, and in an overhead view most of them stay
visible between the pieces. OpenCV's `findChessboardCornersSB` is made for exactly this
(it is normally used with printed calibration patterns).

**Ask for exactly 7×7.** The first version used the `CALIB_CB_LARGER` flag ("return the
largest grid you can find") and then checked that it was 7×7. On a board whose white
squares touch a white border that is a bad idea: it returned 4×3, 8×7 or 7×8 grids, and
the same board turned by 90° gave a different answer. In tests with the real set-up's
framing it found the board half the time. Asking for exactly 7×7 finds it every time.

**Try several versions of the image**, cheapest first (`image_variants`): the plain
grey image (most precise), contrast-stretched (rescues dark or flat frames: a webcam's
first frames, a dim room), stretched at half size (blur and noise become small compared
with the squares), and CLAHE (local contrast, for uneven light). The first version that
shows all 49 corners wins.

**Partial grids.** If a hand, glare or tall pieces hide some corners, no version shows
all 49. Then smaller grids (7×6, 6×6, ... down to 4×4, 7×3) are accepted. A w×h block can
sit in several places inside the 7×7 grid, so each placement is a hypothesis, judged by
`checker_alternation`: the 64 squares of the predicted board, sampled near their
corners (away from the pieces), must alternate light and dark. A placement one square
too far out includes a ring of border that doesn't alternate and scores lower. The best
placement must score well and be clearly ahead of the next one, otherwise the block
is rejected as ambiguous.

## 2. Extend the grid to the outer corners

Inner corner (row r, column c) sits at position (c + 1, r + 1), counting in squares from
one board corner. We fit a homography (the same kind of 3×3 perspective transform as the
warp) from these ideal positions to the detected points. Applying it to (0, 0), (8, 0),
(8, 8) and (0, 8) gives the 4 outer corners, **one square beyond the last inner corners**,
even when pieces hide them or they are slightly out of the image.

On the first real test this was more accurate than manual clicking: the clicked corners
were about 25 px too far out on the rank-1 side, where the pieces hide the corners.

Two checks make this robust (`correct_shift`, `refine_homography`):

- **Shift correction.** The detector sometimes returns a block one row or column off
  (leaning pieces create look-alike junctions). That lattice still sits on real corners
  for most of its points, so checking corners can't see it, but its 8×8 board includes a
  ring of border that doesn't alternate. Every hypothesis is also tried shifted by one
  square, and moved if that clearly improves the alternation.
- **Verify every corner.** All 49 predicted corners are checked in the image: refined to
  sub-pixel accuracy, and required to be an X junction (the squares around it light-dark,
  dark-light). The homography is refitted with RANSAC on the corners that pass; many
  corners hidden by pieces is normal (at least 16 must agree), but a fit most corners
  disagree with is refused.

Finally the shape is checked (convex, not tiny, not absurdly stretched). **If the board
can't be read, an error is raised, never a guess:** in tests with glare, a hand over the
middle, blank, noise and black frames, no frame ever gave a wrong calibration.

## 3. Decide the orientation

The grid alone doesn't say which corner is a1. The board is warped to a top-down view
(with an arbitrary orientation), and each square's centre is measured:

- **texture** (standard deviation of the grey levels): an empty square is nearly
  uniform, a piece adds edges and shading;
- **brightness** (mean grey level).

**Which way do the ranks run?** Pieces stand on the 2 outer rows of two opposite sides.
For both directions (rows and columns) we compare the texture of the 2 + 2 outer rows
with the 4 middle ones. The direction with the strongest contrast is the rank direction.

**Which side is White?** Of the two sides with pieces, the one with the brighter pieces
is White and the darker one is Black. Both sides contain the same number of light and
dark squares, so the squares' colours don't bias the comparison.

**Which corner is a1?** Seen from White's side, a1 is the near-left corner. Every quarter
turn of White's position around the board shifts which on-screen corner that is by one.

## 4. Checks

- **"Light on the right":** a1 must be a dark square. The view is re-warped with a1 at
  the bottom-left and the empty middle squares are compared. If a1 looks light, the
  board is probably turned 90°, or the camera image is mirrored: a warning is shown.
- If the squares don't alternate clearly, the grid is probably misplaced: warning.
- If both sides' pieces look equally bright: warning, check the labels before accepting.
- If no side clearly has pieces, the orientation can't be guessed: error, use manual.

The result is always **shown for confirmation**, with the grid and the corner names drawn
on the live feed. A wrong calibration makes every square wrong, so a person checks it.

## 5. Keep trying: the calibration screen

One attempt on one frame can fail for passing reasons, so the screen doesn't give up
(`vision/auto_search.py`, `vision/calibrate.py`):

- The first ~25 frames after opening the camera are thrown away (`warm_up`): webcams
  deliver dark or blurry frames while exposure and focus settle.
- Detection runs continuously on a background thread, so the live view never freezes.
  It alternates between the latest frame and the average of the last five (only when
  the scene is still: averaging a moving scene gives a ghost).
- A result is only offered after the **same** corners and orientation came out three
  times in a row (within 3 px). A hand passing over the board just delays it.
- All text is in a panel below the camera image, never on top of it (only the grid and
  the corner names are drawn on the board). The window is the camera frame plus 160 px.
- While searching, the screen says why the last attempt failed. **D** saves the current
  frame and that message to `calibration_failures/` (git-ignored) to look at later.

## Orientation without pieces

When recalibrating mid-game (C), there may be no pieces on their starting ranks. If the
pieces can't tell which side is White, the corner names are taken from the **saved
calibration**, provided the board is still where it was (within one square on average):
the one of the 4 possible namings closest to the saved corners is used, with a warning
to check a1. Pieces always win over the saved calibration, so turning the board around
between sessions still works.

## Limitations

- Needs the pieces on (or near) their starting ranks to guess the orientation, unless a
  saved calibration is close by (see above). Otherwise use manual.
- Needs most inner corners visible. Partial grids cope with a hand over one corner or
  tall pieces; a hand over the middle of the board, or strong glare across it, can't be
  read from one frame: the search just keeps going until it clears.
- Assumes the camera image isn't mirrored (OpenCV gives the raw, unmirrored image).
- Not verified on real camera frames yet: all the robustness numbers come from
  synthetic frames (`tests/synthetic_camera.py`) with the real set-up's framing.
- Possible improvement: when recalibrating mid-game, the known position could be used
  to pick the orientation that best matches where the pieces are.
