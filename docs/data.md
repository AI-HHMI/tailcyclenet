# Preparing your data

tailcyclenet reads labelled videos (or image folders) from a dataset folder with a fixed
layout. This page covers what you need for a first dataset. The full specification, with every
column and validation rule, is in [annotation_format.md](annotation_format.md).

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

- A **session** is one recording setup: the same cameras with the same calibration. If the
  calibration changes, start a new session.
- A **group** is one clip: the same stretch of time seen by every camera.
- The `.pq` files are Parquet tables. Write them with pandas or pyarrow.
- Video and image folders can be **symlinks** to your raw data. Nothing needs to be copied.

## The files

**`session.toml`** says what the session holds:

```toml
mode   = "2d"          # "2d" (one camera) or "3d" (two or more calibrated cameras)
units  = "px"          # units of 3D points, e.g. "mm". 2D labels are always pixels.
labels = "annotated"   # "annotated" (placed by a person) or "tracked" (made by a program)
names  = ["nose", "left_ear", "right_ear", "tail_base"]   # keypoint names, in order

[provenance]
source  = "lab rig A, 2025 recordings"
created = "2025-06-01"
```

Add `flip_pairs = [["left_ear", "right_ear"]]` if you want left/right flip augmentation (see
[training.md](training.md#changing-settings)).

**`calibration.toml`** is an [aniposelib](https://github.com/lambdaloop/aniposelib) calibration
file with one section per camera. If you already calibrate with anipose, your file works as is.
For 2D a single camera with its name and image `size` is enough.

**`groups.pq`** has one row per clip: `group_id` (the folder name under `groups/`), `n_frames`,
and optionally `fps`.

**`keypoints.pq`** has one row per labelled point per camera: `group_id`, `frame`, `animal_id`,
`camera`, `bodypart`, `status` and `x`, `y` in pixels. `status` is `visible` (labelled
position), `missing` (looked at, hidden or out of frame) or `projected` (a position with no claim
about whether it was seen). Leave `x`, `y` empty (null) when the point is missing. A point with
no row is simply unlabelled.

**`points3d.pq`** is the same idea in 3D: `group_id`, `frame`, `animal_id`, `bodypart`, `status`
and `x`, `y`, `z` in the session's units. 2D labels are derived from 3D by projection, so you do
not need both.

**`instances.pq`** holds a box per animal per camera (`x0`, `y0`, `x1`, `y1`) with a status:
`labeled`, `present` (the animal is there but not every animal in the frame was labelled) or
`absent`. The detector trains on these boxes. Without this file it can draw boxes around your
keypoints instead (see [training.md](training.md#detector)).

## Things that often go wrong

- **`frame` counts from 0 within the clip.** If you cut clip-001 from frames 100 to 199 of a
  longer recording, the label for recording frame 100 has `frame = 0`. Check that your images or
  video really start at that frame.
- **Keypoint order.** Labels are matched by name, so check that `bodypart` uses exactly the
  spellings in `names`.
- **Frame counts.** `n_frames` must match the frames on disk for every camera.
- **Partly labelled frames.** If you labelled only some of the animals in a frame, add a
  `present` row in `instances.pq` for that camera and frame. Otherwise the unlabelled animals are
  treated as background.
- **Same animal, same id.** `animal_id` must name the same animal in every camera of a frame.
- **Give each label some context.** The model looks at a short run of frames, so a clip with
  unlabelled frames before and after the labelled one trains better than a single-frame clip.
  The context frames need no labels. Frame 0 is the weakest place for a lone label.

## Checking a dataset

Validate a dataset before training. This returns a list of problems (empty means valid):

```python
from tailcyclenet.format import load_dataset, validate_dataset

problems = validate_dataset(load_dataset("my-dataset"), check_images=False)
print("\n".join(problems) or "dataset is valid")
```

Use `check_images=True` to also open every video and image folder (slower).

## Using several datasets

To train on more than one dataset at once, put the dataset folders side by side and pass the
parent folder to `train --data`:

```
datasets/
  mouse-arena/    train/ val/ test/
  rat-cage/       train/ val/ test/
```

Each folder name becomes the dataset name.

## Writing tables from Python

`tailcyclenet.format.write_session` writes a whole session (tables, `session.toml` and
`calibration.toml`) from Python objects and checks it as it goes. The converters in
`scripts/convert/` in the source repository use it for public datasets. They are written for
our file paths but make good starting points.
