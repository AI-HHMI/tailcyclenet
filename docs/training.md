# Training guide

tailcyclenet trains three models. Only the first two are needed to run on new video.

| Model | Command | What it does |
|---|---|---|
| Pose model | `tailcyclenet train` | Finds each keypoint in 2D or 3D, frame by frame. |
| Detector | `tailcyclenet train-detector` | Finds each animal in the frame, so the pose model knows where to look. |
| Quality scorer (optional) | `tailcyclenet train-scorer` | Rates how likely each predicted keypoint is wrong. |

The default settings work well for most datasets. Change them only when you
have a reason.

- [Pose model](#pose-model)
- [Changing settings](#changing-settings)
- [Detector](#detector)
- [Quality scorer](#quality-scorer)
- [What a run folder holds](#what-a-run-folder-holds)

## Pose model

```bash
tailcyclenet train --data my-dataset --out runs/my-pose
```

`--data` is a dataset folder with `train/` and optionally `val/` and `test/`
inside (see [data.md](data.md)). It can also be a folder that holds several
dataset folders, to train one model on all of them. Each dataset folder's
name is used as its dataset name.

Training starts from a pretrained tracker (`ai-hhmi/tracktail-static-animal`,
downloaded from Hugging Face the first time) and fine-tunes it on your labels.
The default is 60,000 iterations, about a day on one L4 GPU.

Useful options:

| Option | Meaning |
|---|---|
| `--iters 20000` | Train for fewer (or more) iterations. |
| `--devices 2` | Number of GPUs. Default: all visible GPUs. |
| `--device cpu` | Run on the CPU (slow, for small tests only). |
| `--precision bf16-mixed` | Mixed precision instead of the default full precision. |
| `--num-workers 4` | Data-loading processes per GPU (default 8). |
| `--no-resume` | Start the schedule again instead of continuing the run in `--out`. |
| `--no-wandb` | Do not log to Weights & Biases. |

To continue a stopped run, run the same command again. See
[troubleshooting.md](troubleshooting.md#resuming-or-restarting-training) for
resuming and multi-GPU details.

## Changing settings

Settings live in TOML files. You never copy the full recipe: write a small file
with only the keys you want to change, and pass it with `--config`. It is
layered on top of the built-in recipe. A misspelled key is an error, so a typo
cannot silently train with the default.

```toml
# my-pose.toml
[data]
path = "my-dataset"

[training]
n_iterations = 100000
```

```bash
tailcyclenet train --config my-pose.toml --out runs/my-pose
```

Settings people change most:

| Key | Default | When to change it |
|---|---|---|
| `[training].n_iterations` | `60000` | Raise to 100,000 to 120,000 for large datasets. |
| `[training].checkpoint_path` | `"ai-hhmi/tracktail-static-animal"` | Start from another model: a Hugging Face repo, a local checkpoint folder, or an earlier run folder. |
| `[data].flip_2d_prob` | `0.0` | Set to `0.5` to add mirror-flipped training images. Needs `flip_pairs` in every `session.toml`. |
| `[data].flip_2d_modes` | `["horizontal"]` | Add `"vertical"` for top-down views, where up and down are interchangeable. |
| `[model].intrinsic_embedding` | `true` | Set to `false` when your camera intrinsics are only approximate. |
| `[data].num_workers` | `8` | Data-loading processes per GPU. Same as `--num-workers`. |

For crowded 3D scenes with many animals, a source checkout also has
`configs/set3d.toml`, a recipe that keeps track of all animals at once.

## Detector

The detector is trained from a config file that names the data and the output folder:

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

On the command line only `--out`, `--iters` and `--device` can be changed.
Everything else goes in the config file. The default is 8,000 iterations.

Settings people change:

| Key | Default | When to change it |
|---|---|---|
| `[training].iters` | `8000` | Train longer or shorter. |
| `[data].boxes` | `"instances"` | Set to `"keypoints"` if your `instances.pq` boxes do not match the animals well. The box is then drawn around the labelled keypoints. |
| `[data].boxes_by_dataset` | `{}` | The same choice per dataset, when training on several, e.g. `{ my-mouse = "keypoints" }`. |
| `[training].batch_size` | `8` | Lower it if the GPU runs out of memory. |

Train one detector per dataset. `infer` refuses a detector trained on a
different dataset unless you pass `--allow-detector-transfer`.

The detector starts from ImageNet weights that are downloaded once. See
[troubleshooting.md](troubleshooting.md#no-internet-access) for machines
without internet.

## Quality scorer

The quality scorer is an optional second model. It looks at predicted or
tracked keypoints and rates how likely each one is wrong. Use it to find the
frames worth checking by hand, for example before adding tracked data to your
training set.

Train it from the same data and the pose run you will use for inference:

```bash
tailcyclenet train-scorer --data my-dataset --checkpoint runs/my-pose --out runs/my-scorer
```

If you changed a `[model]` setting for the pose model (for example
`intrinsic_embedding`), make the same change in the scorer's config: the two
models must match. `--fresh` starts again instead of continuing a run in `--out`.

Then either:

- **Rank a tracked dataset for review.** `score` writes a ranked list of the
  stretches most likely to be wrong. Your data is only read, never changed.

  ```bash
  tailcyclenet score --run runs/my-scorer --data my-tracked-dataset --split train \
    --out qc/ --device cuda:0
  ```

  `qc/report.txt` lists the worst windows first. `qc/scores.pq` has a score per
  frame and keypoint. Lower means more likely wrong. The scores rank frames
  within one dataset. They are not probabilities, and there is no fixed
  threshold.

- **Add scores to inference output.** Pass `--scorer runs/my-scorer` to `infer`.
  The predictions do not change. Each keypoint gets a `quality_score` column in
  `points2d.pq`.

## What a run folder holds

| Path | What it is |
|---|---|
| `checkpoints/` | Saved weights. `checkpoint_last.pth` is the latest. `checkpoint_best.pth` scored best on validation. |
| `config.toml` | The full settings the run used. |
| `keypoint_registry.toml` | The keypoint names the model knows. |
| `provenance.toml` | Code version, data and command line. |
| `log.jsonl` | Training and validation metrics. |

Commands that take a run folder (`infer --pose`, `infer --detector`,
`package --run`) use the latest checkpoint unless you name another one. To share
a model as a single file, see `tailcyclenet package` in [cli.md](cli.md#package).
