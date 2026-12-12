# Troubleshooting and FAQ

Short answers to the problems people hit most. Every command also explains its
own options: `tailcyclenet <command> --help`.

- [Running without a GPU](#running-without-a-gpu)
- [Choosing GPUs and using several](#choosing-gpus-and-using-several)
- [Resuming or restarting training](#resuming-or-restarting-training)
- [No internet access](#no-internet-access)
- [Library errors at import](#library-errors-at-import)
- [Inference runs out of memory](#inference-runs-out-of-memory)
- [Common inference refusals](#common-inference-refusals)
- [Render cannot find the video](#render-cannot-find-the-video)

## Running without a GPU

Everything runs on a CPU-only machine, just slowly. Use it for small tests,
not real training.

- `train` and `train-scorer` switch to CPU when no GPU is visible. You can also
  force it with `--device cpu`, even on a GPU machine.
- `train-detector` and `infer` also switch to CPU when no GPU is visible.
- `score` runs on CPU unless you pass `--device cuda:0`.

On a CPU-only machine, `--devices -1` (the default) means one process.

## Choosing GPUs and using several

`train` and `train-scorer` use every visible GPU by default (`--devices -1`).

| You want | Do this |
|---|---|
| One specific GPU | `--devices 1 --device cuda:1` |
| Some of the GPUs | `CUDA_VISIBLE_DEVICES=0,2 tailcyclenet train ...` |
| A fixed number | `--devices 2` |

`--device cuda:N` names a single GPU, so it cannot be combined with
`--devices` above 1. tailcyclenet refuses that instead of silently ignoring
`--device`. Use `CUDA_VISIBLE_DEVICES` to choose which GPUs a multi-GPU run
uses.

With several GPUs:

- each GPU takes one training example per step, so more GPUs means a bigger batch;
- iteration counts (`--iters`, `[training].n_iterations`) are totals, not per GPU;
- `--num-workers` is per GPU, so lower it if you run out of CPU memory;
- `--precision` accepts `32-true` (default) or `bf16-mixed`. `16-mixed` is refused.

## Resuming or restarting training

Run the same command again with the same `--out`. Training continues from the
last checkpoint in that folder.

- Resume with the same `--devices` as the original run. If the count differs,
  tailcyclenet stops and tells you which value to use.
- `--no-resume` starts the schedule from the beginning in the same folder.
- `train-scorer` uses `--fresh` for the same purpose.

## No internet access

Compute nodes often have no internet. Inference loads only your own
checkpoints and needs no downloads. Training needs pretrained weights once:

**Pose training** starts from `ai-hhmi/tracktail-static-animal` on Hugging Face.
Download it on a machine with internet, into a cache that the compute node can
read:

```bash
export HF_HOME=/shared/cache/huggingface    # any folder both machines can see
hf download ai-hhmi/tracktail-static-animal model.pth
```

Then on the compute node set the same `HF_HOME` and `HF_HUB_OFFLINE=1`.
To start from a different model, set `[training].checkpoint_path` to a local
file or folder.

**Detector training** uses ImageNet ConvNeXt-T weights. It looks for them in
`$TAILCYCLENET_CACHE_DIR/torch/hub/checkpoints/`, by default
`~/.cache/tailcyclenet/torch/hub/checkpoints/`. If the file is missing and the
download fails, the error names the exact file to copy there:

```bash
mkdir -p ~/.cache/tailcyclenet/torch/hub/checkpoints
curl -L -o ~/.cache/tailcyclenet/torch/hub/checkpoints/convnext_tiny-983f1562.pth \
  https://download.pytorch.org/models/convnext_tiny-983f1562.pth
```

## Library errors at import

**`CXXABI_1.3.15' not found` (often from `import scipy.optimize`).** The
system's C++ library is older than the one in your environment and is being
loaded first. The pixi environment fixes this for you. With pip or conda, put
the environment's `lib` folder first:

```bash
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"
```

**Slow start-up on a network file system.** Python reads many small files when
it imports torch. The pixi environment sets
`PYTHONPYCACHEPREFIX=~/.cache/tailcyclenet/pycache` so compiled files stay on
the local disk. You can set the same variable in any environment.

**Memory grows steadily in data-loader workers.** The pixi environment sets
`MALLOC_ARENA_MAX=2`, which keeps it flat. Set it yourself outside pixi.

## Inference runs out of memory

- `--max-ram 32` (or the `TAILCYCLENET_MAX_RAM_GB` environment variable) caps
  the host memory (RAM) used for video frames, in GB. The results do not change.
- `--no-camera-batch` encodes the cameras of a 3D run one at a time instead of
  together, which lowers the GPU memory peak.
- `--max-frames 500` runs a short piece first, to check settings before a long video.

## Common inference refusals

| Message mentions | What to do |
|---|---|
| `--max-animals` with `--videos` | Say how many animals to look for, e.g. `--max-animals 2`. |
| `--units` on a 3D run | Give the calibration's units, e.g. `--units mm`. |
| `--cam-regex` | With a multi-camera calibration, give a pattern that pulls the camera name out of each file name. |
| camera lengths disagree | Add `--trim-to-shortest` to cut every camera to the shortest video. |
| a detector trained on another dataset | Add `--allow-detector-transfer` if that is what you meant. |
| `--identity` with `--videos` | `--identity` needs `--data` (a session folder) and a 2D run. |
| the output session directory is not empty | `--out` must be a new or empty folder. Nothing is overwritten or deleted for you. |

A prediction folder whose `session.toml` says `complete = false` is from a run
that stopped early. Reading tools refuse it. Delete the folder (or choose a new
`--out`) and run the command again.

## Render cannot find the video

`render` finds the source video through the prediction's own record of where
its input came from. If you moved the data since, point it at the new location
with `--data`.
