# What inference writes

You ran `tailcyclenet infer --out predictions/session-05`. What is in that
folder, and how do you get the numbers out? That is this page.

The short version: the output is a **prediction session**, a folder in the same
layout as a labelled session (see [preparing your data](data.md)). The same
tools read both, and you can load everything into numpy arrays with one
function.

```
predictions/session-05/
  session.toml        # keypoint names, units, how the run was made
  calibration.toml    # the cameras used
  groups.pq           # one row per clip
  points2d.pq         # 2D keypoints per camera, in pixels
  points3d.pq         # 3D keypoints (3D runs only)
  instances.pq        # one box per animal per camera per frame
  windows.pq          # per-window diagnostics
  identity.json       # only with --identity
```

One thing to check first: `session.toml` says `complete = true` once the run has
finished. A folder with `complete = false` is from a run that stopped early,
and the reading tools refuse it. Delete it and run again: `infer` only writes
into a new or empty `--out` folder, so nothing of yours gets overwritten.

## Just give me the arrays

`load_predictions` loads a whole prediction session into arrays, one entry per
clip:

```python
from tailcyclenet.format import load_predictions

preds, meta = load_predictions("predictions/session-05")
for key, clip in preds.items():          # key is "<session>/<group>"
    print(key, clip["animal_ids"], clip["pred"].shape)
```

Each entry holds:

| key | shape | meaning |
|---|---|---|
| `pred` | animals x frames x keypoints x 3 (3D) or x 2 (2D) | positions |
| `pred2d` | animals x frames x cameras x keypoints x 2 | per-camera pixel positions |
| `conf` | animals x frames x keypoints | visibility score as a logit (above 0 means visible) |
| `boxes` | animals x frames x cameras x 4 | boxes, when present |
| `animal_ids` | | the id of each row of `pred` |

Points the model did not predict are NaN.

## The tables, if you prefer dataframes

All tables are Parquet. Load them with pandas (`pd.read_parquet`) or polars.

**`points2d.pq`**, one row per keypoint per camera per frame:

| column | meaning |
|---|---|
| `group_id`, `camera`, `frame` | which clip, camera and frame. `frame` counts from 0 within the clip. |
| `animal_id` | which animal (see below) |
| `bodypart` | keypoint name |
| `x`, `y` | position in pixels of the video as stored |
| `visibility_probability` | how likely the point is visible in this camera, 0 to 1 |
| `confidence_probability` | the model's confidence in the position, 0 to 1 |
| `quality_score` | only with `--scorer`: lower means more likely wrong |

**`points3d.pq`** (3D runs), one row per keypoint per frame: `group_id`, `frame`,
`animal_id`, `bodypart`, `x`, `y`, `z` in the session's units, `score` (how
likely the point is visible) and `status` (`visible` when `score` is above 0.5,
otherwise `missing`). A `missing` row still carries the model's best guess for
the position, so you can decide what to do with it.

**`instances.pq`**: the box around each animal in each camera and frame
(`x0`, `y0`, `x1`, `y1` in pixels).

Both point tables also carry `window`, `window_start` and `window_stop`, which
say which stretch of video produced each estimate. You can ignore them unless
you are debugging.

## Which animal is which?

By default the animals are followed through the video, so an `animal_id` names
the same animal from start to end, as far as the tracker can tell. Swaps can
happen when animals touch or cross. If you have several look-alike animals,
`--identity` (2D) adds a pass that learns what each animal looks like and fixes
swaps; see [several animals](cli.md#several-animals).

## Is it any good?

Two quick ways to check a prediction session:

- `tailcyclenet eval predictions/session-05 --data my-dataset` compares against
  your labels: error in mm or pixels, PCK, coverage and, for several animals,
  tracking scores (MOTA, IDF1).
- `tailcyclenet render --pred predictions/session-05 --out renders/` draws the
  keypoints on the video, one colour per animal, so an identity swap shows as a
  colour change. It writes one `.mp4` per clip and camera.

See the [command reference](cli.md) for all options.
