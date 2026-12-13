# Command reference

This page is for looking things up: every command, the options you are likely
to need, and their defaults. The defaults work well for most data, so most
runs need only a few flags. For a walkthrough, start with the
[README](../README.md). Every command also explains itself with
`tailcyclenet <command> --help`, which lists *all* options, including the ones
this page leaves out.

| command | what it does |
|---|---|
| [`train`](#train) | train a pose model on your labels |
| [`train-detector`](#train-detector) | train the detector that finds each animal |
| [`train-scorer`](#train-scorer) | train a scorer that flags likely tracking errors |
| [`infer`](#infer) | track videos with a trained model |
| [`eval`](#eval) | compare predictions with labels |
| [`render`](#render) | draw predictions on the video |
| [`score`](#score) | rank tracked data from most to least likely wrong |
| [`package`](#package) | turn a training run into one file to share |

## train

```bash
tailcyclenet train --data my-dataset --out runs/my-pose
```

| option | default | meaning |
|---|---|---|
| `--data` | | a dataset folder, or a folder of dataset folders |
| `--out` | | the run folder. Run the same command again to resume. |
| `--config` | built-in recipe | a TOML file that changes settings (see [training.md](training.md#changing-settings)) |
| `--iters` | 60000 | training steps |
| `--devices` | all visible GPUs | how many GPUs to use |
| `--device` | `cuda:0` | which GPU, when using one. `cpu` runs on the CPU (slow, for testing). |
| `--precision` | `32-true` | `bf16-mixed` uses less memory |
| `--num-workers` | 8 | data loading processes per GPU |
| `--no-resume` | | start again from step 0 even if `--out` has a checkpoint |
| `--no-warm-start` | | start from random weights instead of the pretrained tracker |
| `--no-wandb` | | do not log to Weights & Biases |

See [training.md](training.md) for what the run folder holds and how long training takes.

## train-detector

```bash
tailcyclenet train-detector --config my-detector.toml
```

The dataset and the output folder are set in the config file:

```toml
[data]
path = "my-dataset"

[training]
out = "runs/my-detector"
```

On the command line only `--out`, `--iters` (default 8000) and `--device` can be changed. See
[training.md](training.md#detector).

## train-scorer

```bash
tailcyclenet train-scorer --data my-dataset --checkpoint runs/my-pose --out runs/my-scorer
```

The scorer learns which predictions your pose model tends to get wrong. See
[the quality scorer](training.md#quality-scorer) for when it is worth training
one.

| option | meaning |
|---|---|
| `--data` | the labelled dataset |
| `--checkpoint` | the pose run you track with. The scorer starts from its weights. |
| `--out` | the run folder (required) |
| `--iterations` | training steps (default 60000) |
| `--devices`, `--device`, `--num-workers`, `--no-wandb` | as for `train` |
| `--fresh` | start again from step 0 even if `--out` has a checkpoint |

## infer

`infer` needs a pose model, a detector, input and an output folder.

```bash
# 2D: one camera, one or more videos (each video is one clip)
tailcyclenet infer --pose runs/my-pose --detector runs/my-detector \
    --videos videos/*.mp4 --max-animals 1 --out predictions/day1

# 3D: several calibrated cameras
tailcyclenet infer --pose runs/my-pose --detector runs/my-detector \
    --videos videos/*.mp4 --calibration calibration.toml --cam-regex 'cam([0-9]+)_' \
    --units mm --max-animals 1 --out predictions/day1

# a session folder in the dataset layout (labelled or not)
tailcyclenet infer --pose runs/my-pose --detector runs/my-detector \
    --data my-dataset/test/session-05 --out predictions/session-05
```

`--out` must be a new or empty folder. [outputs.md](outputs.md) describes what is written there.

### Input

| option | meaning |
|---|---|
| `--pose` | a pose run folder or a packaged `.pth` file |
| `--detector` | a detector run folder or a packaged `.pth` file |
| `--videos` | video files to track |
| `--data` | one session folder in the dataset layout, instead of `--videos` |
| `--calibration` | an anipose calibration file. With two or more cameras the run is 3D. |
| `--cam-regex` | how to read the camera name from a file name. The part in brackets is the camera, the rest of the name is the clip. For `cam1_trial3.mp4`, `'cam([0-9]+)_'` gives camera `1` and clip `trial3`. Camera names must match the calibration file. |
| `--units` | units of the calibration, e.g. `mm`. Required for 3D video input. |
| `--fps` | frame rate to record, if the video files have the wrong one |
| `--trim-to-shortest` | cut all cameras of a clip to the shortest video |
| `--session-id` | name of the output session (default: the videos' folder name) |

### Several animals

These two options matter most when there is more than one animal.

**`--max-animals N`** is how many animals to track in each frame. It is required with
`--videos`. With `--data` it defaults to the number of labelled animals in each clip. Set it to
the real number of animals: too low and some animals are never tracked, too high and the tracker
may follow background or split one animal in two.

**`--identity`** (2D only) adds a pass that learns what each animal looks like in this video and
uses that to keep each animal's id the same from start to end, even after the animals touch or
cross. Use it when animals look alike and ids swap. It needs `--data` (a session folder, not
`--videos`) and writes `identity.json` next to the predictions. Where it is not confident, it
leaves the ids as tracked.

```bash
tailcyclenet infer --pose runs/my-pose --detector runs/my-detector \
    --data my-dataset/test/session-05 --max-animals 4 --identity --out predictions/session-05
```

| option | default | meaning |
|---|---|---|
| `--identity-n` | `--max-animals` | how many animals to tell apart, if different |
| `--identity-bridge` | off | a lighter repair for swaps after close contact. It drops some detections to keep ids right. Not together with `--identity`. |
| `--max-move` | 1.25 | how far an animal may move between frames and keep its id, in box sizes |
| `--max-age` | 24 (2D), 8 (3D) | frames an animal may go unseen before its id is dropped |

### Other useful options

| option | default | meaning |
|---|---|---|
| `--start-frame`, `--end-frame` | whole clip | track only part of each clip (`--end-frame` is one past the last frame) |
| `--max-frames N` | | track only the first N frames, for a quick test |
| `--groups` | all | comma-separated clip names to track |
| `--split` | `test` | with `--data` pointing at a whole dataset, which split to use |
| `--device` | `cuda:0` | GPU to run on, or `cpu` |
| `--scorer` | | a scorer run: adds a `quality_score` to each point (lower = more likely wrong) |
| `--det-score` | 0.01 | lowest detector score to accept. Raise it if background is detected as animals. |
| `--min-views` | 2 | 3D: cameras that must see an animal. 1 also keeps animals seen by one camera. |
| `--pose-checkpoint` | latest | which checkpoint of the pose run, e.g. `checkpoint_best.pth` |
| `--allow-detector-transfer` | | allow a detector trained on another dataset |

### Speed and memory

These change speed and memory use, not the result.

| option | default | meaning |
|---|---|---|
| `--precision` | `bf16` | number format for the video encoder: `fp32`, `bf16` or `fp16` |
| `--no-camera-batch` | | encode cameras one at a time: lower GPU memory |
| `--max-ram GB` | | cap on host memory for video frames (or set `TAILCYCLENET_MAX_RAM_GB`) |

The remaining options in `infer --help` (window, refine, box prompt, association and
diagnostic settings) are for model development. Their defaults are the tested ones.

## eval

```bash
tailcyclenet eval predictions/session-05 --data my-dataset
```

Prints the error (mm in 3D, pixels in 2D), PCK, coverage (the share of labelled points that got
a prediction) and, with several animals, MOTA and IDF1, each with a confidence interval.

| option | default | meaning |
|---|---|---|
| `--data` | | the labelled dataset (required) |
| `--split` | `test` | which split holds the labels |
| `--pck` | per mode | PCK thresholds, comma-separated |
| `--vs other/` | | compare with a second prediction folder on the same points |
| `--chunk N` | | score long clips in N-frame pieces, for tighter intervals |

## render

```bash
tailcyclenet render --pred predictions/session-05 --out renders/session-05
```

Writes one `.mp4` per clip and camera, named `<session>__<clip>__<camera>.mp4`. Each animal has
its own colour, so an identity swap shows as a colour change.

| option | default | meaning |
|---|---|---|
| `--groups`, `--cams` | all | which clips and cameras to draw |
| `--start-frame`, `--end-frame` | the predicted range | draw part of the video |
| `--zoom N` | 0 | follow the animal with an N-pixel window. 0 draws the whole frame. |
| `--boxes` | | also draw the detector boxes |
| `--skeleton` | | TOML file with `skeleton = [["nose", "neck"], ...]` lines to draw |
| `--draw` | `pred` | 3D only: `keypoints` draws each camera's own 2D estimate, `both` draws both |
| `--fps` | 15 | frame rate of the written video |
| `--max-side` | 1600 | shrink frames so the longer side is at most this many pixels |
| `--data` | | where the source data is now, if it moved since inference |

## score

```bash
tailcyclenet score --run runs/my-scorer --data my-tracked-dataset --split train \
    --out qc/ --device cuda:0
```

Scores every keypoint of an already-tracked dataset (in the dataset layout, `labels = "tracked"`)
and writes `scores.pq` and a worst-first `report.txt` to `--out`. Lower scores mean more likely
wrong. Use the ranking to decide what to check or relabel first. The scores are not
probabilities. The dataset is only read.

| option | default | meaning |
|---|---|---|
| `--split` | `test` | which split to score |
| `--session` | | score one session only |
| `--device` | `cpu` | use `cuda:0` for speed |
| `--top` | 10 | rows per section of the report |
| `--limit N` | | stop after N windows, for a quick look |

## package

```bash
tailcyclenet package --kind pose --run runs/my-pose --out my-pose.pth
tailcyclenet package --kind detector --run runs/my-detector --out my-detector.pth
tailcyclenet package --kind scorer --run runs/my-scorer --out my-scorer.pth
```

Makes one smaller file from a training run, with the training state removed. The file works
anywhere a run folder does (`infer --pose`, `--detector`, `--scorer`). It uses the latest
checkpoint. Add `--checkpoint best` for the one that scored best on validation.
