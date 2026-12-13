# Preparing your data

Before tailcyclenet can learn from your labels, it needs to find them. This page
shows the folder layout it reads, what goes in each file, and the mistakes we
see most often, so your first dataset goes smoothly.

If you just want the shape of it: videos (or image folders) live in one folder
per clip, and the labels live next to them in small tables. Nothing needs to be
converted to a special binary format, and your raw videos never need to be
copied.

The full specification, with every column and rule, is in
[annotation_format.md](annotation_format.md). You do not need to read it to make
a first dataset.

## The layout

```
my-dataset/
  train/                      # used for training
    session-01/               # one recording setup (same cameras, same calibration)
      session.toml            # keypoint names, 2D or 3D, units
      calibration.toml        # camera geometry (one camera for 2D)
      groups.pq               # one row per clip
      keypoints.pq            # 2D labels, per camera        (optional)
      points3d.pq             # 3D labels                    (optional)
      instances.pq            # boxes around each animal     (optional)
      groups/
        clip-001/
          cam0.mp4            # one video per camera, or
          cam0/000000.jpg ... # one image folder per camera
  val/                        # checked during training
  test/                       # held out for evaluation
```

Two words come up everywhere, so here is what they mean:

- A **session** is one recording setup: the same cameras with the same
  calibration. Moved a camera? Start a new session.
- A **group** is one clip: the same stretch of time, seen by every camera at
  once. Most people just call it a clip; the tables call it `group_id`.

The `.pq` files are [Parquet](https://parquet.apache.org/) tables: ordinary
dataframes you can write with pandas (`df.to_parquet(...)`) or pyarrow, and open
in anything that reads Parquet. Video and image folders can be **symlinks** to
your raw data, so a dataset costs almost no disk space.

## The files, one by one

**`session.toml`** introduces the session: what it holds and what the points mean.

```toml
mode   = "2d"          # "2d" (one camera) or "3d" (two or more calibrated cameras)
units  = "px"          # units of 3D points, e.g. "mm". 2D labels are always pixels.
labels = "annotated"   # "annotated" (placed by a person) or "tracked" (made by a program)
names  = ["nose", "left_ear", "right_ear", "tail_base"]   # keypoint names, in order

[provenance]
source  = "lab rig A, 2025 recordings"
created = "2025-06-01"
```

If you plan to train with mirror-flipped images, add
`flip_pairs = [["left_ear", "right_ear"]]` so left and right swap correctly
(see [changing settings](training.md#changing-settings)).

**`calibration.toml`** describes the cameras. It is an
[aniposelib](https://github.com/lambdaloop/aniposelib) calibration file, so if
you already calibrate with anipose, your file works as is. For 2D there is
nothing to calibrate: a single camera with its name and image `size` is enough.

**`groups.pq`** lists your clips: one row per clip with `group_id` (the folder
name under `groups/`), `n_frames`, and optionally `fps`.

**`keypoints.pq`** is where your 2D labels live: one row per labelled point per
camera, with `group_id`, `frame`, `animal_id`, `camera`, `bodypart`, `status`
and `x`, `y` in pixels. The `status` tells the model what you are claiming:

- `visible`: you placed the point where the body part can be seen.
- `missing`: you looked, and it is hidden or out of frame. Leave `x`, `y` null.
- `projected`: a position with no claim about whether it was seen (for example
  a 3D point projected into this camera).

A point with no row at all is simply unlabelled, and the model ignores it.

**`points3d.pq`** is the same idea in 3D: `group_id`, `frame`, `animal_id`,
`bodypart`, `status` and `x`, `y`, `z` in the session's units. If you have 3D
labels you do not also need 2D ones: they are derived by projection.

**`instances.pq`** holds a box around each animal per camera and frame
(`x0`, `y0`, `x1`, `y1`) with a status: `labeled`, `present` (the animal is
there, but you did not label every animal in that frame) or `absent`. The
detector trains on these boxes. No boxes? It can draw them around your labelled
keypoints instead (see [the detector](training.md#detector)).

## Things that often go wrong

These are the mistakes we see most. A minute of checking here saves a confusing
training run later.

- **`frame` counts from 0 within the clip.** If you cut clip-001 from frames
  100 to 199 of a longer recording, the label for recording frame 100 has
  `frame = 0`. Check that your video really starts where you think it does.
- **Names must match exactly.** Labels are matched by name, so `bodypart` must
  use exactly the spellings in `names`. `"tailbase"` is not `"tail_base"`.
- **Frame counts must agree.** `n_frames` in `groups.pq` must match the frames
  on disk, for every camera.
- **Say so when a frame is only partly labelled.** If you labelled some animals
  in a frame but not all, add a `present` row in `instances.pq` for that camera
  and frame. Otherwise the unlabelled animals teach the detector that animals
  are background.
- **Same animal, same id.** `animal_id` must name the same animal in every
  camera of a frame.
- **Give each label some context.** The model learns from short runs of frames,
  not single images. A clip with unlabelled frames before and after the labelled
  one trains better than a single-frame clip, and the context frames need no
  labels. Frame 0 is the weakest place for a lone label.

## Checking a dataset

Before training, ask tailcyclenet to check your dataset. It returns a list of
problems; an empty list means you are good to go:

```python
from tailcyclenet.format import load_dataset, validate_dataset

problems = validate_dataset(load_dataset("my-dataset"), check_images=False)
print("\n".join(problems) or "dataset is valid")
```

Use `check_images=True` to also open every video and image folder. It is slower,
but it catches frame-count mismatches.

## Using several datasets

To train one model on several datasets, put the dataset folders side by side
and pass the parent folder to `train --data`:

```
datasets/
  mouse-arena/    train/ val/ test/
  rat-cage/       train/ val/ test/
```

Each folder name becomes the dataset name.

## Writing tables from Python

You do not have to build the tables by hand.
`tailcyclenet.format.write_session` writes a whole session (the tables,
`session.toml` and `calibration.toml`) from Python objects and checks it as it
goes. The converters in `scripts/convert/` in the source repository use it for
public datasets. They are written for our file paths, but they make good
starting points for your own converter.
