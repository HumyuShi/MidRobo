# 4. Seeing and measuring

There is no depth camera: 3-D positions come from the colour pictures and the calibrated camera
models (multi-view intersection of outlines across `agentview` and `wrist`).

A good order of work:
1. **Look.** `robot.look('all', tile=True)` puts both cameras side by side in one picture.
   `robot.look('agentview', grid=True)` draws a pixel grid. To read a pixel you will point at,
   enlarge the region around it: `robot.look('agentview', crop=(x0, y0, x1, y1), zoom=3)`; the
   labels on an enlarged picture are still full-picture pixels, so pass what you read as it is.
2. **Find.** `robot.find('agentview', 'black bowl')` returns every instance, best first. The words
   find by appearance: "left", "second" or "nearest" do not pick an instance - choose among the
   masks by their centroids, or point at the one you mean: `robot.find('agentview', at=(312, 233))`.
   Points (`labels` 1 on it, 0 not on it) or a `box` separate touching things. Check outlines with
   `robot.look('agentview', masks=[m1, m2])` before acting on them.
3. **Measure.** `robot.measure('black bowl')` outlines it in every camera that sees it and
   intersects their cones in 3-D; `robot.measure(mask)` (or `('agentview', (x, y))`) starts from
   one outline and finds the same object in the other camera. With 1 view only, the height (and so
   the position along the camera's line of sight) is a guess based on the table plane `z = 0`.
   Words measure the best match and list other matches with their positions: measure the one you
   mean by a Mask or a pixel.
4. **Measure again from close by** whenever a Thing says it was seen by 1 view only, and before
   any tight grasp or placement. Bring the wrist camera 25-35 cm above it pointing straight down
   (e.g. `robot.goto((x, y, 0.30), pitch=90)`), then call `robot.measure(thing)`: combining
   `agentview` and `wrist` pins down both its height and footprint to a few millimetres without
   depth.
5. **Check before committing** a motion near objects and fixtures: draw the target -
   `robot.look('wrist', marks=[('world', xyz, 'target')])` - or ask `robot.to_pixel(xyz, cam)`.

Fixtures (drawers, doors, handles, knobs, racks, the table) can be measured by naming the part
(`'drawer handle'`, `'stove knob'`) or pointing at it from two views. `robot.to_world(cam, (x, y),
pair=(cam2, (x2, y2)))` triangulates any specific point (a handle, rim, or corner) seen in both
cameras directly from RGB pixels.

Good to know:
- Everything reads the CURRENT pictures. After anything moved, positions from before are stale:
  `robot.measure(thing)` measures the object again near where it was.
- agentview sees the whole workspace from about a metre away: small things are a few dozen pixels
  wide there. The wrist camera gives the close second view needed for accurate 2-view 3-D
  reconstruction.
- The robot's own pixels are left out of measurements. An object behind or under the arm is
  partly hidden: lift the arm or move it aside (or `robot.home()`) before measuring there. A held
  object measures badly; work out where it is from the gripper.
- Read the ⚠ and notes of every Thing before using it: `1 view` warnings mean the height was
  guessed; hover the wrist camera over it and re-measure to get 2 views.
- A mask is the best match for the words, not proof of identity: a low score, an odd place or a
  size that does not fit means it found something else. Scenes often hold look-alike things (two
  bowls, two mugs, several boxes): check with `robot.look(cam, masks=[...])` that the outline is
  the one the instruction means. Where the instruction tells them apart by a relation ("the bowl
  next to the plate", "the left plate"), work the relation out from the measured positions
  (section 2 says which way left and right are meant).
- `robot.to_world(cam, (x, y))` without `z=` or `pair=` checks measured objects first and
  otherwise intersects the ray with the table plane (`z = 0`). With `z=0.05` it intersects the
  horizontal plane at `z = 0.05`. With `pair=(cam2, (x2, y2))` it triangulates two pixels across
  the two cameras and reports how far apart the rays pass (more than ~5 mm means the two pixels do
  not show the same point).
- `robot.image(cam)` gives the raw RGB picture for your own analysis (colours, cv2).
