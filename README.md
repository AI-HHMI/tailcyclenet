# TailCycleNet

Track animal body parts in video. TailCycleNet follows keypoints (nose, paws, tail, ...) through
time, on one camera (2D) or on a calibrated multi-camera rig (3D), for one animal or a group of
them. You label a few frames of your own data, finetune the pretrained tracker on them, and run
the model on new videos.

What you can do with it:

- **2D pose** from a single camera, in pixels.
- **3D pose** from two or more calibrated cameras, in your rig's units (mm, cm, ...).
- **Several animals at once**, with an animal detector that finds each one and a tracker that
  follows it from frame to frame.
- **Keep identities** across a whole video, using what each animal looks like (2D).
- **Train on your own labels**, starting from a pretrained model, on one GPU or several.
- **Check results**: accuracy against held-out labels, videos with the keypoints drawn on, and a
  per-frame quality score that points you at frames likely to be wrong.
- **Share a model** as a single file.

Rough cost: inference runs at about 20 frames per second per camera on an NVIDIA L4 GPU, using
about 500 MB of GPU memory per camera. Finetuning on a new dataset takes about a day on one L4.

## Install

You need Python 3.11 or newer and, for real work, an NVIDIA GPU.

```bash
# 1. PyTorch built for your CUDA version (the default PyPI wheel is often CPU-only)
pip install torch --index-url https://download.pytorch.org/whl/cu128

# 2. TailCycleNet
pip install tailcyclenet
```

This gives you the `tailcyclenet` command. Check it with `tailcyclenet --help`.

To work from a source checkout instead, use [pixi](https://pixi.sh):

```bash
git clone https://github.com/AI-HHMI/tailcyclenet && cd tailcyclenet
pixi install
pixi run tailcyclenet --help
```

The first training run downloads the pretrained tracker from Hugging Face, and the first detector
training run downloads ImageNet weights. On a machine without internet access, see
[Troubleshooting](docs/troubleshooting.md#my-machine-has-no-internet).

## The workflow

```
label frames ──> train pose model ──> train detector ──> run on videos ──> check results
                 (tailcyclenet train) (train-detector)   (infer)          (eval, render, score)
```

Every command has `--help`. The [command reference](docs/cli.md) lists the options you are most
likely to need. The defaults work well for most projects: you rarely need to change more than
the paths.

### 1. Prepare your labels

TailCycleNet reads one simple folder format: a dataset folder with `train/`, `val/` and `test/`
splits, each holding one folder per recording session. A session holds its videos (or frame
folders), a camera calibration, and the labels as small Parquet tables.

```
my-dataset/
  train/
    session-01/
      session.toml          # keypoint names, 2D or 3D, units
      calibration.toml      # cameras (one nominal camera for 2D)
      groups.pq             # the clips in this session
      keypoints.pq          # your 2D labels (and/or points3d.pq for 3D)
      groups/<clip>/<camera>.mp4
  val/
  test/
```

See [Preparing your data](docs/data.md) for how to get your labels into this layout, and the
[full specification](docs/annotation_format.md) for every detail.

### 2. Train a pose model

```bash
tailcyclenet train --data my-dataset --out runs/my-pose
```

This finetunes the pretrained tracker on your labels. It uses every visible GPU by default, saves
checkpoints in `runs/my-pose/checkpoints/`, and picks up where it left off if you run the same
command again. Logging goes to Weights & Biases; add `--no-wandb` if you do not use it.

Useful options: `--iters` (training length, default 60000), `--devices` (number of GPUs),
`--device cpu` (a quick test without a GPU). See [Training your models](docs/training.md).

### 3. Train an animal detector

The detector finds each animal so the pose model knows where to look. It needs a small config
file that says where your data is:

```toml
# my-detector.toml
[data]
path = "my-dataset"

[training]
out = "runs/my-detector"
```

```bash
tailcyclenet train-detector --config my-detector.toml
```

The detector learns from the boxes in your labels (`instances.pq`), or from boxes around the
labelled keypoints when there are none.

### 4. Run on new videos

**2D, one camera.** Each video is treated as its own clip:

```bash
tailcyclenet infer --pose runs/my-pose --detector runs/my-detector \
    --videos videos/ --max-animals 1 --out predictions/my-videos
```

**3D, several cameras.** Pass the calibration, a pattern that picks the camera name out of each
file name, and the units of the calibration:

```bash
tailcyclenet infer --pose runs/my-pose --detector runs/my-detector \
    --videos videos/ --calibration calibration.toml --cam-regex 'cam([0-9]+)_' \
    --units mm --max-animals 2 --out predictions/my-rig
```

Here `cam0_trial3.mp4` and `cam1_trial3.mp4` become cameras `0` and `1` of clip `trial3`. The
calibration uses the [anipose](https://anipose.readthedocs.io) format.

**Labelled data.** To run on a session that is already in the dataset format, pass `--data` with
the session folder instead of `--videos`.

The output is a folder in the same format as the input, with predicted keypoints in
`points2d.pq` (2D) and `points3d.pq` (3D). See [What inference writes](docs/outputs.md) for how to read them.

### 5. Several animals

Two options matter most when there is more than one animal in view:

- `--max-animals N`: how many animals to track per frame. Required with `--videos`. With
  `--data`, it defaults to the number of labelled animals.
- `--identity`: keep each animal's identity for the whole video (2D, with `--data`). After
  tracking, it learns what each animal looks like and relabels the tracks so that animal `0`
  stays animal `0`. If it cannot tell the animals apart with confidence, the tracks are left as
  they were. The decision is saved in `identity.json` next to the predictions.

```bash
tailcyclenet infer --pose runs/my-pose --detector runs/my-detector \
    --data my-dataset/test/session-05 --max-animals 4 --identity --out predictions/session-05
```

Other options worth knowing are in [Inference options](docs/cli.md#infer).

### 6. Check the results

```bash
# accuracy against the labels of a test session
tailcyclenet eval predictions/session-05 --data my-dataset

# draw the predictions on the video
tailcyclenet render --pred predictions/session-05 --out renders/session-05
```

`eval` reports keypoint error, PCK and, for several animals, tracking metrics (MOTA, identity
switches). `render` writes one video per clip and camera.

You can also train a **quality scorer** that rates every predicted frame, so you can review the
worst ones first. See [Quality scorer](docs/training.md#quality-scorer).

### 7. Share a model

```bash
tailcyclenet package --kind pose     --run runs/my-pose     --out my-pose.pth
tailcyclenet package --kind detector --run runs/my-detector --out my-detector.pth
```

A packaged `.pth` file works anywhere a run folder does (`--pose my-pose.pth`,
`--detector my-detector.pth`). It holds the weights, the config and the keypoint names, without
the training state.

## Documentation

- [Documentation index](docs/index.md)
- [Command reference](docs/cli.md)
- [Training your models](docs/training.md)
- [Preparing your data](docs/data.md) and the [full specification](docs/annotation_format.md)
- [What inference writes](docs/outputs.md)
- [Troubleshooting and FAQ](docs/troubleshooting.md)

## Development

From a source checkout:

```bash
pixi run test       # fast tests
pixi run test-all   # every test
pixi run lint       # ruff
```

## License

BSD-3-Clause. See [LICENSE](LICENSE).
