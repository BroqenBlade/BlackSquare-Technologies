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
(it is normally used with printed calibration patterns). With the `CALIB_CB_LARGER`
flag it returns the largest grid it can find, and we require the full 7×7: with fewer
rows we couldn't tell where the board ends.

## 2. Extend the grid to the outer corners

Inner corner (row r, column c) sits at position (c + 1, r + 1), counting in squares from
one board corner. We fit a homography (the same kind of 3×3 perspective transform as the
warp) from these ideal positions to the 49 detected points. With 49 points for 8
unknowns, small detection errors average out. Applying it to (0, 0), (8, 0), (8, 8) and
(0, 8) gives the 4 outer corners, **one square beyond the last inner corners**, even when
pieces hide them or they are slightly out of the image.

On the first real test this was more accurate than manual clicking: the clicked corners
were about 25 px too far out on the rank-1 side, where the pieces hide the corners.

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

## Limitations

- Needs the pieces on (or near) their starting ranks to guess the orientation. In the
  middle of a game, use K (keep the saved calibration) or manual.
- Needs all 49 inner corners visible: no hands over the board, no strong glare.
- Assumes the camera image isn't mirrored (OpenCV gives the raw, unmirrored image).
- Possible improvement: when recalibrating mid-game, the known position could be used
  to pick the orientation that best matches where the pieces are.
