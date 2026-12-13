# Training your models

You have labelled some frames. Now you teach the models what your animals look like.
This page walks through that, from the first training run to a model you can share.

There are three models, and you only need the first two to run on new video:

| Model | Command | Think of it as |
|---|---|---|
| Pose model | `tailcyclenet train` | the part that finds each body part (nose, paws, tail...) in every frame |
| Detector | `tailcyclenet train-detector` | the part that finds each animal, so the pose model knows where to look |
| Quality scorer (optional) | `tailcyclenet train-scorer` | a second opinion that points at predictions likely to be wrong |

The defaults work well for most datasets. You can train a good model without
changing a single setting, and this page tells you when changing one is worth it.

- [Training the pose model](#pose-model)
- [Changing settings](#changing-settings)
- [Training the detector](#detector)
- [Finding frames worth checking: the quality scorer](#quality-scorer)
- [What is in a run folder?](#what-a-run-folder-holds)

## Pose model

One command trains the pose model on your labels:

```bash
tailcyclenet train --data my-dataset --out runs/my-pose
```

That is usually all you need. Here is what happens:

- Training starts from a pretrained tracker (`ai-hhmi/tracktail-static-animal`,
  downloaded from Hugging Face the first time) and fine-tunes it on your labels.
  You are not starting from zero, which is why a few labelled frames go a long way.
- It runs for 60,000 iterations, about a day on one L4 GPU. It uses every GPU it
  can see, so more GPUs finish sooner.
- Everything is saved in `runs/my-pose` as it goes. If training stops for any
  reason, run the exact same command again and it picks up where it left off.

`--data` is your dataset folder, with `train/` and optionally `val/` and `test/`
inside (see [preparing your data](data.md)). You can also point it at a folder
that holds several datasets, to train one model on all of them at once.

Options you might reach for:

| Option | When you want it |
|---|---|
| `--iters 20000` | A shorter run, for a first look. Raise it for large datasets. |
| `--devices 2` | Use exactly two GPUs instead of all of them. |
| `--device cpu` | A smoke test on a laptop. Too slow for real training. |
| `--precision bf16-mixed` | Less GPU memory, slightly different numerics. |
| `--num-workers 4` | Fewer data-loading processes per GPU, if CPU memory is tight. |
| `--no-resume` | Start over from step 0 in the same folder. |
| `--no-wandb` | Skip Weights & Biases logging. |

For picking GPUs and resuming, see
[troubleshooting](troubleshooting.md#how-do-i-choose-gpus-or-use-several).

## Changing settings

You never edit the built-in recipe. Instead, write a small TOML file with only
the settings you want to change, and pass it with `--config`. It is layered on
top of the defaults:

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

A misspelled key is an error, so a typo cannot silently train with the default
you meant to change.

The settings people change most, and why:

| Key | Default | Change it when... |
|---|---|---|
| `[training].n_iterations` | `60000` | your dataset is large: 100,000 to 120,000 gives the model more time. |
| `[training].checkpoint_path` | `"ai-hhmi/tracktail-static-animal"` | you want to start from another model: a Hugging Face repo, a local checkpoint folder, or one of your earlier runs. |
| `[data].flip_2d_prob` | `0.0` | you want mirror-flipped training images: set `0.5`. Every `session.toml` then needs `flip_pairs` so left and right swap correctly. |
| `[data].flip_2d_modes` | `["horizontal"]` | your camera looks straight down: add `"vertical"`, since up and down are interchangeable in a top-down view. |
| `[model].intrinsic_embedding` | `true` | your camera intrinsics are only approximate: set `false` so the model does not rely on them. |
| `[data].num_workers` | `8` | CPU memory is tight. Same as `--num-workers`. |

For crowded 3D scenes with many animals, a source checkout also has
`configs/set3d.toml`, a recipe that keeps track of all the animals at once.

## Detector

The pose model needs to know where each animal is before it can find body
parts. That is the detector's job, and it trains from your same labels.

Write a small config file that says where the data is and where the run goes:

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

Detector training is much shorter than pose training: 8,000 iterations by
default. On the command line only `--out`, `--iters` and `--device` can be
changed; everything else goes in the config file.

Settings worth knowing:

| Key | Default | Change it when... |
|---|---|---|
| `[training].iters` | `8000` | you want a longer or shorter run. |
| `[data].boxes` | `"instances"` | your `instances.pq` boxes do not hug the animals well: set `"keypoints"` and boxes are drawn around the labelled keypoints instead. |
| `[data].boxes_by_dataset` | `{}` | you train on several datasets and want that choice per dataset, e.g. `{ my-mouse = "keypoints" }`. |
| `[training].batch_size` | `8` | the GPU runs out of memory: lower it. |

Train one detector per dataset. If you point `infer` at a detector trained on a
different dataset it will say so, and you can insist with
`--allow-detector-transfer`.

The detector starts from ImageNet weights that are downloaded once. On a
machine without internet, see [offline training](troubleshooting.md#my-machine-has-no-internet).

## Quality scorer

Which predictions should you trust? The quality scorer answers that. It is an
optional third model that looks at predicted keypoints and rates how likely
each one is wrong, so you can spend your review time on the frames that need it.

Train it from the same data, starting from the pose run you will actually use
for inference (the two share an encoder):

```bash
tailcyclenet train-scorer --data my-dataset --checkpoint runs/my-pose --out runs/my-scorer
```

If you changed a `[model]` setting for the pose model (say
`intrinsic_embedding`), make the same change in the scorer's config: the two
models must match. `--fresh` starts over instead of continuing a run in `--out`.

Then use it in one of two ways:

- **Find the worst stretches of a tracked dataset.** `score` reads a dataset of
  tracks and writes a ranked list, worst first. Your data is only read, never
  changed.

  ```bash
  tailcyclenet score --run runs/my-scorer --data my-tracked-dataset --split train \
    --out qc/ --device cuda:0
  ```

  Open `qc/report.txt` and start at the top: those are the stretches most worth
  checking or relabelling. `qc/scores.pq` has the score of every frame and
  keypoint. Lower means more likely wrong. The scores rank frames within one
  dataset; they are not probabilities, and there is no magic threshold.

- **Score predictions as you make them.** Pass `--scorer runs/my-scorer` to
  `infer`. The predictions themselves do not change; each keypoint just gets a
  `quality_score` column in `points2d.pq`.

## What a run folder holds

Every training run leaves a folder you can come back to:

| Path | What it is |
|---|---|
| `checkpoints/` | The saved weights. `checkpoint_last.pth` is the latest; `checkpoint_best.pth` scored best on validation. |
| `config.toml` | Every setting the run used, defaults included. Handy when you wonder "what did I actually run?" |
| `keypoint_registry.toml` | The keypoint names the model knows. |
| `provenance.toml` | Code version, data and command line, so a result can be traced back. |
| `log.jsonl` | Training and validation metrics as the run went. |

Commands that take a run folder (`infer --pose`, `infer --detector`,
`package --run`) use the latest checkpoint unless you name another one. To turn
a run into a single file you can send to a collaborator, see
[package](cli.md#package).
