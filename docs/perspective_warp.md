# How the perspective warp works

Used by `vision/board_view.py`, calibrated with `vision/calibrate.py`.

## The problem

The camera looks at the board from an angle, so in the image the board is not a square:
it is a trapezoid (more generally, any four-sided shape). The far ranks look smaller
than the near ones, and the squares are not evenly spaced in pixels. That makes it hard
to answer "which pixels belong to e4?".

The warp fixes this by turning the camera image into a **top-down view**: an 800×800
image where the board is a perfect square and every chess square is exactly 100×100 px.
After that, finding a square is simple arithmetic.

## The idea: a homography

The board is flat. Any mapping from one flat plane (the board) to another (the camera
image) through a pinhole camera is a **perspective transform**, also called a
**homography**. It is described by a 3×3 matrix `H`:

```
[x']   [h11 h12 h13] [x]
[y'] = [h21 h22 h23] [y]        then   u = x' / w',  v = y' / w'
[w']   [h31 h32 h33] [1]
```

`(x, y)` is a pixel in the camera image and `(u, v)` is where it lands in the top-down
image. The division by `w'` at the end is what produces perspective: it is how distant
things get "shrunk" or, in reverse, "stretched back" to their true size. Without the
bottom row (`h31`, `h32`), this would only be an ordinary rotate/scale/shear (an
*affine* transform), which can't undo perspective.

The matrix has 9 numbers, but scaling all of them by the same factor gives the same
result, so there are only **8 unknowns**. Each point correspondence ("this camera pixel
goes to that board pixel") gives 2 equations (one for `u`, one for `v`). So **4 points
give 8 equations**, exactly enough to solve for `H`. This is why calibration needs
exactly 4 clicks, and why no three of them may lie on a line.

## In the code

1. **Calibration** (`vision/calibrate.py`): you click the outer corners of a1, h1, h8
   and a8 in the camera image. These are saved in `calibration.json`, along with the
   frame size they were clicked on (pixel coordinates only make sense at that size).

2. **Destination corners** (`vision/board_view.py`): we decide where each corner must
   end up in the 800×800 image. For White's view, a1 is at the bottom-left:

   | Corner | Camera pixel (clicked) | Top-down pixel |
   |---|---|---|
   | a1 | (x₁, y₁) | (0, 800) |
   | h1 | (x₂, y₂) | (800, 800) |
   | h8 | (x₃, y₃) | (800, 0) |
   | a8 | (x₄, y₄) | (0, 0) |

   Image y increases **downwards**, so rank 1 has the large y value.

3. **Solve for H**: `cv2.getPerspectiveTransform(camera_corners, board_corners)`
   solves the 8 equations. It is done once at start-up, because H only depends on where
   the camera and board are, not on what is on the board.

4. **Warp each frame**: `cv2.warpPerspective(frame, H, (800, 800))` builds the top-down
   image. For each output pixel it applies the *inverse* of H to find where that pixel
   came from in the camera image, and samples (interpolates) the colour there. Working
   backwards like this means every output pixel gets a value, with no holes.

5. **Square geometry**: with 100 px squares, square `file f, rank r` (both counted from
   0) has its top-left corner at `x = 100·f`, `y = 100·(7 − r)`. Its centre is 50 px
   further in each direction. For example e4 (f = 4, r = 3) has its centre at (450, 450).

## Why the order of the clicks matters

The matching between the clicked points and the destination corners is by position in
the list. If you clicked h1 first instead of a1, the board would come out rotated or
mirrored, and every square name would be wrong. Clicking corners by name (a1, h1, h8,
a8) also means the result doesn't depend on which side of the board the camera is on.

## Limitations to keep in mind

- **Only the board surface is corrected.** The homography is exact for points *on the
  board plane*. Pieces stick up out of that plane, so in the top-down view a tall piece
  appears to lean away from the camera, and its head can cover the square behind it.
  This is why occupancy detection will look at a small circle at each square's centre:
  a piece's base sits there, while the leaning top usually spills into the edges of the
  next square. Placing the camera higher and closer to directly overhead reduces the
  lean.
- **The camera and board must not move** after calibration. Even a small bump shifts
  every square. Re-run `python -m vision.calibrate` if anything moves.
- **Lens distortion is ignored.** Wide-angle webcams bend straight lines slightly,
  especially near the edges of the image. A homography can't fix that. If the grid
  lines don't line up with the real squares near the edges, the fix is a proper camera
  calibration (`cv2.calibrateCamera` with a printed chessboard pattern), which is a
  possible future step.
- **Click accuracy matters.** A corner clicked 5 px off shifts nearby squares by a
  similar amount. At 1280×720 a 5 px error is usually small compared with a square, but
  it is worth zooming in on the outline after clicking and redoing it if it looks off.
