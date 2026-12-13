# Troubleshooting and FAQ

Stuck? Start here. These are the questions and errors people hit most, with
short answers. If yours is not here, every command explains its own options:
`tailcyclenet <command> --help`.

- [Can I run without a GPU?](#can-i-run-without-a-gpu)
- [How do I choose GPUs, or use several?](#how-do-i-choose-gpus-or-use-several)
- [Training stopped. How do I continue?](#training-stopped-how-do-i-continue)
- [My machine has no internet](#my-machine-has-no-internet)
- [Import fails with a library error](#import-fails-with-a-library-error)
- [Inference runs out of memory](#inference-runs-out-of-memory)
- [infer refuses to start](#infer-refuses-to-start)
- [render cannot find the video](#render-cannot-find-the-video)

## Can I run without a GPU?

Yes. Everything runs on a CPU-only machine, just slowly, so use it for small
tests rather than real training.

- `train`, `train-scorer`, `train-detector` and `infer` switch to the CPU
  automatically when no GPU is visible. You can also force it with
  `--device cpu`, even on a GPU machine.
- `score` runs on the CPU unless you pass `--device cuda:0`.

On a CPU-only machine, `--devices -1` (the default) simply means one process.

## How do I choose GPUs, or use several?

`train` and `train-scorer` use every GPU they can see by default
(`--devices -1`). To change that:

| You want | Do this |
|---|---|
| One specific GPU | `--devices 1 --device cuda:1` |
| Some of the GPUs | `CUDA_VISIBLE_DEVICES=0,2 tailcyclenet train ...` |
| A fixed number | `--devices 2` |

`--device cuda:N` names a single GPU, so it cannot be combined with `--devices`
above 1. tailcyclenet refuses that combination instead of silently ignoring
your choice. To pick which GPUs a multi-GPU run uses, set
`CUDA_VISIBLE_DEVICES`.

Good to know when using several GPUs:

- Each GPU takes one training example per step, so more GPUs means a bigger
  batch, not more steps.
- Iteration counts (`--iters`, `[training].n_iterations`) are totals, not per
  GPU.
- `--num-workers` is per GPU. Lower it if you run out of CPU memory.
- `--precision` accepts `32-true` (the default) or `bf16-mixed`. `16-mixed` is
  refused.

## Training stopped. How do I continue?

Run the same command again with the same `--out`. Training continues from the
last checkpoint in that folder; nothing is lost.

- Resume with the same `--devices` as the original run. If the count differs,
  tailcyclenet stops and tells you which value to use.
- Want to start over instead? `--no-resume` restarts the schedule from step 0
  in the same folder. `train-scorer` calls this `--fresh`.

## My machine has no internet

Compute nodes often have no internet, and that is fine: **inference needs no
downloads at all**, only your own checkpoints. Training needs pretrained
weights once, so fetch them on a machine with internet and share the cache.

**Pose training** starts from `ai-hhmi/tracktail-static-animal` on Hugging Face:

```bash
export HF_HOME=/shared/cache/huggingface    # any folder both machines can see
hf download ai-hhmi/tracktail-static-animal model.pth
```

Then on the compute node, set the same `HF_HOME` and `HF_HUB_OFFLINE=1`.
To start from a different model, set `[training].checkpoint_path` to a local
file or folder instead.

**Detector training** uses ImageNet ConvNeXt-T weights. It looks for them in
`$TAILCYCLENET_CACHE_DIR/torch/hub/checkpoints/`, by default
`~/.cache/tailcyclenet/torch/hub/checkpoints/`. If the file is missing and the
download fails, the error names the exact file to copy there:

```bash
mkdir -p ~/.cache/tailcyclenet/torch/hub/checkpoints
curl -L -o ~/.cache/tailcyclenet/torch/hub/checkpoints/convnext_tiny-983f1562.pth \
  https://download.pytorch.org/models/convnext_tiny-983f1562.pth
```

## Import fails with a library error

**`CXXABI_1.3.15' not found` (often from `import scipy.optimize`).** Your
system's C++ library is older than the one in your Python environment, and it
is being loaded first. The pixi environment fixes this for you. With pip or
conda, put the environment's `lib` folder first:

```bash
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"
```

**Imports are slow on a network file system.** Python reads many small files
when it imports torch. The pixi environment sets
`PYTHONPYCACHEPREFIX=~/.cache/tailcyclenet/pycache` so compiled files stay on
the local disk. You can set the same variable in any environment.

**Memory grows steadily in data-loader workers.** The pixi environment sets
`MALLOC_ARENA_MAX=2`, which keeps it flat. Set it yourself outside pixi.

## Inference runs out of memory

Three knobs, none of which change the results:

- `--max-ram 32` (or the `TAILCYCLENET_MAX_RAM_GB` environment variable) caps
  the host memory (RAM) used for video frames, in GB.
- `--no-camera-batch` encodes the cameras of a 3D run one at a time instead of
  together, which lowers the GPU memory peak.
- `--max-frames 500` runs a short piece first, so you can check settings before
  committing to a long video.

## infer refuses to start

`infer` checks its inputs before doing any work, and tells you what is missing.
The messages people meet most:

| Message mentions | What to do |
|---|---|
| `--max-animals` with `--videos` | Say how many animals to look for, e.g. `--max-animals 2`. |
| `--units` on a 3D run | Give the calibration's units, e.g. `--units mm`. |
| `--cam-regex` | With a multi-camera calibration, give a pattern that pulls the camera name out of each file name. |
| camera lengths disagree | Add `--trim-to-shortest` to cut every camera to the shortest video. |
| a detector trained on another dataset | Add `--allow-detector-transfer` if that is what you meant. |
| `--identity` with `--videos` | `--identity` needs `--data` (a session folder) and a 2D run. |
| the output session directory is not empty | `--out` must be a new or empty folder. Nothing is overwritten or deleted for you. |

If a prediction folder's `session.toml` says `complete = false`, that run
stopped early and the reading tools refuse it. Delete the folder (or choose a
new `--out`) and run the command again.

## render cannot find the video

`render` finds the source video through the prediction's own record of where
its input came from. If you moved the data since inference, point it at the new
location with `--data`.
