# Changelog

## 0.6.3 (2026-12-18)

### Behaviour changes (pose training defaults differ from 0.6.2)
The pose training defaults in `configs/base.toml` changed, so a run started with the defaults trains differently from a 0.6.2 run. To reproduce a 0.6.2 run, set the 0.6.2 value shown in brackets.
- Seed: `[training].seed` defaults to 0, which draws a fresh seed from OS entropy at every launch, a resume included, so a resumed run no longer replays its first data stream. The drawn value is written to `provenance.toml` as `seed_used`. Any other integer fixes the seed (0.6.2 used 23).
- Augmentation: `aug_prob` 0.25 (was 0.4) and `aug_rotation_deg` 45 (was 180). Rotation 180 stalled some seeds for more than 10k iterations.
- Encoder unfreeze: `video_encoder_requires_grad` 2000 (was 10000), `video_encoder_finetune_last_n_layers` 12 (was 8) and `encoder_lr_scale` 1.0 (was 0.1), so the encoder trains at full learning rate from iteration 2000 (60k runs, 2 seeds, tracktail-static init).
- Prompt dropout: `prompt_dropout` 0.8 (was 0.5), `box_prompt_dropout` 0.1 (was 0.3) and `mode_3d_frac` 0.9 (was 0.7).
- Optimizer: `weight_decay` 0.02 (was 0.002), and `warmup_steps` and `muon_warmup_steps` 2000 (were 500).
- Muon Newton-Schulz steps default to 4 (was torch's 5), set by the new key `[training.optimizer].muon_ns_steps`. Four steps change the orthogonalised update, so this is a change to the math, not an equivalent speedup. Set `muon_ns_steps = 5` to keep the torch update.

### New
- `n_frames = 1` trains and infers on single-frame windows.
- Pose encoder ladder: new encoder architectures in `tailcyclenet/pose/encoders.py` (DINOv3 image and video, ResNet-50, CSPNeXt-m, the original V-JEPA 2 ViT-L, and random-init variants). The rung configs are in `configs/ladder/`.
- `seed_used` in `provenance.toml` records the seed each run drew.

### Documentation
- The README is rewritten for users: install, the train-and-run workflow, several animals, and checking results. New pages in `docs/`: an index, a command reference, training, preparing data, outputs, and troubleshooting (no GPU, choosing GPUs, offline use, library errors).
- Help text: `infer --refine` now says it is off by default in 2D and 3D (it used to say on in 3D). `--refine-px`, `--box-prompt`, `--anchor`, `--precision`, `--camera-batch` and the `--identity` options are reworded in plain words, and `infer --device`, `infer --max-animals`, `score --device/--top/--limit`, `render --fps/--max-side`, `train --no-warm-start` and the `eval` arguments gained help. `tailcyclenet render --help` shows its own name. No behaviour change.

### Lint
- Comment-lint findings are moved from comments into docstrings in `infer/window.py`, `pose/encoders.py`, `pose/optim.py` and `configs/base.toml`. No behaviour change.

## 0.6.2 (2026-12-11)

### Fixes
- Detector training: a warped training view keeps its grey border at exactly 114 (`PAD`) through the photometric gain and the strong augmentations. The gain and the noise used to change the border, so `normalize_input` and `invert` counted it as image content, and the equalise histogram spiked near 65% grey. Detector runs trained with augmentation on 0.6.2 see slightly different border pixels, so their numbers move.
- `--device cuda:N` with `--devices` above 1 is refused on CPU-only hosts too. It used to be accepted there and the device choice was silently ignored. `--device cpu` is unchanged.

### New config key
- `[data].translate` in `configs/detector.toml`: the random shift of the train similarity, uniform in +-`translate` of the frame size per axis. Larger values push animals toward and past the frame edges, where their boxes are clipped. The default 0.08 is the value every earlier run used, so default runs are unchanged. Must be in [0, 0.5].

### Lint
- Ruff E731 is fixed (a lambda assignment became a `def`), and comment-lint findings moved into docstrings. No behaviour change.

## 0.6.1 (2026-12-08)

### Behaviour changes (defaults differ from 0.6.0)
- `--crop-inflate` defaults to 1.05 for every inference run, box prompt or not (was 1.0 plain, 1.5 with a box prompt). Pass `--crop-inflate 1.0` for the old crop. Training keeps its crop_inflate settings.
- 2D link patience: `infer --max-age` defaults to 24 for tracker-less linking (2D, or 3D without `--track`), was 8. The 3D `--track` keeps 8, and an explicit `--max-age` is used as given. On 33-fish 2D clips it cut slot changes on the crowded labelled window from 22 to 15.
- `--identity` defaults to `--identity-pixel contrastive` (was the global-segment `g4` net) and `--identity-bar video` (was the pooled `frozen` bar, which sits near 0.89 at 33 fish, above what random columns reach). Pass `--identity-pixel g4 --identity-bar frozen` for the previous gate.
- Detector training: an instance-labelled box that a frame or tile edge cuts off is clipped to its visible part. It used to lose its off-frame corners, which collapsed the box to a sliver at its inner side and taught off-animal boxes next to wall animals. Under `--augment-strong`, cutout now withholds a target it hides by more than 70%, as its docstring said; it used to stay a positive. Detector runs trained on 0.6.1 see different targets, so their numbers move.

### New switches
- `--refill-radius` (default 3.0): 2D two-stage linking reopens a lapsed row only on a free box within 3 box sides of where the row was lost (nearest first; any free box after 240 frames past `--max-age`). `<= 0` restores the location-blind refill, which on 33-fish clips seated a lapsed row on an unrelated, often wall, box in 76-91% of switches. Recorded in `[provenance]`.
- `--identity-pixel contrastive | g4`, `--identity-bar video | frozen` and `--identity-n N` (0 = `--max-animals` if set, else the modal number of tracked rows per frame) choose the pixel-ID net, gate bar and identity count of `--identity`. The choices are recorded in `identity.json`.
- Contrastive pixel-ID net (`tailcyclenet/identity/contrastive.py`): an idtracker.ai-v6-style contrastive embedding on box-centred crops of 0.6 body length at 64 px, with 360-degree rotation augmentation, k-means into N identities.

### Fixes
- `--identity` gate: the pixel column may have fewer classes than the rows (rows that are sometimes empty or spare). It used to be skipped unless its class count equalled the row count.

## 0.6.0 (2026-11-24)

### Behaviour changes (defaults differ from 0.5.0)
The first bullets below change default outputs: box-FiLM is the default pose model again, `hard_frac` is derived (3D 0, 2D 0.5),
3D `infer` defaults to `--anchor none` and detector boxes to `--box-prompt detector`, and the single-view lift head is on by default.

### Changes that move numbers
- `train` defaults to the plain box-FiLM model again (`[model].set_decoder = false`; report 86/90): from tracktail-static, 20k, 2 seeds the
  MoE beat neither box-FiLM arm in 2D and no set-only arm beat box-FiLM in 2D or on 3dpop. The MoE (`true`) and PBM4 (`"only"`,
  `configs/set3d.toml`, crowded 3D roots like social-dannce) stay opt-ins. An unset `[data].hard_frac` is derived: 0.5 for a set decoder, and
  for box-FiLM 0.0 on a 3D root / 0.5 on a 2D one (mixed-mode folders 0.0, printed). Resuming a MoE run folder with the default config is
  refused by the strict load, and the message says to state `set_decoder = true`. The init (`checkpoint_path`) is unchanged.
- `infer` on a 3D session defaults to `--anchor none` for a plain box-FiLM checkpoint (3dpop -1.13 mm MPJPE vs `carry`, OVC on; a printed line
  says so); 2D and MoE checkpoints keep `carry`. A box-FiLM checkpoint given `--detector` / `--boxes` defaults to `--box-prompt detector`
  (every window) instead of `firstonly`. Pass `--anchor carry` / `--box-prompt firstonly` for the old outputs.
- Camera offsets were applied twice with aniposelib-pytorch >= 1.1.0 (offset-aware cameras): `triangulate_group` added `rig.offset` to the stored image-pixel labels before `cgroup.triangulate` and subtracted it again in its residual, so every 3D-annotated dataset with a crop offset reprojected about the offset away, failed the 0.05-body gate and gave no training windows. It now triangulates the stored pixels as they are. `Rig.offset` is kept in step with each camera's own `offset` (construction and assignment push it into the camera), `render.project` no longer subtracts the offset a second time, and the qdmouse4m / tuthill_fly converters pass image pixels.
- `train` adds the single-view lift head by default (`[model].lift_head = true`, 8 layers x 256, `[training.losses].lift_loss_weight = 0.5`;
  report 83 §9): a set-lifter over each camera's own detached predicted 2D, trained per camera on every 3D item. A one-camera 3D
  inference takes its 3D from it (`--no-lift-head` keeps the stock output, recorded as `lift_head` in `[provenance]`); multiview
  output is bit-identical. A checkpoint without the head loads and infers as before. Resuming an older run folder with the new
  default needs `lift_head = false`. A set-only model (`set_decoder = "only"`) lifts every set query against its matched target.
- A warm start from a multi-root base (e.g. univ-mouse) now copies the identity rows of a single-root finetune: they were matched on
  the base's prefixed names (`allen-mouse-combined-nose`) against the run's unprefixed ones (`nose`), so every row started fresh.
- (superseded by the box-FiLM default above) `train` defaulted to the v7 MoE (`[model].set_decoder = true`, `hard_frac = 0.5` when unset) in 2D AND 3D; `configs/moe.toml` is gone (it was the
  default). Explicit `set_decoder = false` / `"only"` and any written `hard_frac` win. A resume of an older plain run folder must now state
  `set_decoder = false`. A 3D MoE deploys `--moe-route contact` unless told otherwise (E1-only measured better in 3D, report 79).
- `--identity-slot-chunk` defaults to auto (0): all decoded slots in one tracktail call, which is the identity-exact one (chunking changes births:
  K = 16 / 8 / 4 differ at 100 fish, K = 8 already at 20). It chunks, with a warning, only when the memory estimate says one call would not fit the GPU.
  The K used and whether the decode was exact are recorded in `[provenance]` and `identity.json`.

### Speed
- New `[training.speed]`: bf16 autocast (only on native-bf16 GPUs) and `torch.compile` of encoder/decoder blocks (capability 7.0+)
  are the pose training defaults; the staged unfreeze resets the compile cache so released blocks train.
  `encoder_activation_checkpointing = "auto"` checkpoints only trainable encoder blocks, on under 32 GB, and an OOM turns it on and retries.
- The train step reads loss and grad norms once per step, copies cameras non-blocking, and builds the Hungarian cost on the device.

### Dependencies
- `tracktail>=0.6.2,<1` (was 0.6.0). 0.6.1 unpinned numpy (pixi.lock keeps 1.26) and requires `opencv-python>=4.10.0.84` (the lock moves
  4.9.0.80 -> 4.11.0.86); 0.6.2 adds `pyarrow` and the `[training.speed]` helpers of its own `train.py`. No tailcyclenet call site changed.

## 0.5.0 (2026-11-16)

### Features and behaviour changes (since 0.4.2)
- `infer --identity`: 2D TrackGraph v7 + v8 pixel-ID identity post-pass (rotation-blind pixel net, detector-box crops).
- Mixture-of-experts pose models (box-FiLM + set decoder) in 2D and 3D, routed with `--moe-route e1 | e2 | contact`.
- Tight detector boxes everywhere (`box_target` is `square` / `tight`); `--refine` is off by default in 2D and 3D.

### Dependencies
- `tracktail>=0.6.0,<1` (was 0.5.0). 0.6.0 pins `numpy==1.26`, so the env stays on numpy 1.26 even though the pixi `numpy` spec is now `*`.
- `aniposelib` git branch `pytorch` replaced by PyPI `aniposelib-pytorch>=1.1.0` (import name still `aniposelib`; also required by tracktail 0.6.0).
  Its `Camera.project` returns numpy for numpy input, so two tests no longer call `.detach().cpu()` on it.

## 0.4.1 (2026-10-21)

### Changes that move numbers
- `--assoc-fast` is on by default: byte-identical association, about 1.9x faster (`--no-assoc-fast` is the reference loop).
- `--refine-carry-fallback` (R4) is on by default in 3D: a camera with no box, or a box that disagrees with the fresh carried
  pose, is cropped from that pose; it stands down on a duplicate carry and when the carried crop is off in scale. 3dpop test:
  clean boxes MOTA unchanged, 25% dropped boxes +0.065, 25% swapped boxes +0.170. `--no-refine-carry-fallback` restores the
  old crops.
- `eval --min-match-kpts` defaults to 0.5; pass 0 to reproduce numbers published before 0.4.1.

### New opt-in switches
- `--box-corrupt` (diagnostic), `--refine-consensus` (residual-only camera consensus), `--crop-inflate-adaptive`,
  `--refine-all-cams`, `--track-camera-claims`, `--track-age-decay`, `--track-affinity-2d`, `--assoc-res-max-sides`,
  `--assoc-score-order`, `--assoc-random-drop` (diagnostic). All measured null or mixed on 3dpop; see each `--help`.

## 0.4.0 (2026-10-19)

Architecture cleanup (`dev/plans/architecture_cleanup.md`, untracked). **Import paths break; the CLI does not.**
`tailcyclenet <command>` and `scripts/*.py` keep their names and flags, except the deleted ones below.

### Layout
- One level of packages: `format/ data/ loader/ pose/ detector/ scorer/ infer/ evaluation/ render/`, plus
  `config.py runtime.py checkpoints.py distributed.py memory.py packaging.py tracktail_compat.py`.
- `infer/` is the whole deployment program (detection, association, tracking, bridge, scorer QC, `--videos`).
- `scripts/` is `convert/ export/ dataset_tools/ diagnostics/ tools/ cluster/` plus the command shims; the converter
  rename table is `scripts/convert/README.md`. New `tailcyclenet package` command.
- The wheel ships only `base.toml`, `detector.toml`, `scorer.toml` from `configs/`.

### Changes that move numbers
- Detector recipe: one NMS centre distance (0.3) for selection and deployment; FPs on GT-less groups are counted;
  mosaic paste avoids the view's own boxes; `[training].seed` seeds augmentation.
- Muon: `kpt_embed` and the missing-query tokens train at `kpt_lr` (older Muon checkpoints warm-start, not resume).
- 3D rotation augmentation no longer writes visibility 0 on unassessed camera slots.
- Val/test windows that fail to build are skipped, not swapped; scorer val pools correctly across ranks.
- `--vis-thresh` is a per-camera gate on `vis_pred_2d`; a 3D row is withheld only when every camera is gated.
- `eval` scores a ranged run only inside its `[provenance]` frame range.
- A resumed run continues its sampler stream instead of replaying it; a resume on a different `--devices` count is
  refused.

### Deleted (raise by name where they were flags/keys)
- Detector keypoint branch (`--pose-nms`, `--crop-source keypoints`, `[data].keypoints`), legacy detector
  architectures (`trimmed`, `nano`..`x`, COCO pretraining), `--det-input-wh`, the report-73 transfer flags.
- `--independent-windows`, `--fill-from`, pre-marker prediction-session readers.
- Scorer `--window-offset`, `[data].val_offset`, unreachable corruption gates and aliases (accepted at inert values),
  the per-root scorer configs.
- `TAILCYCLENET_READER_CACHE`, deepfly3d v1/v2 converters, pre-schema resume branches.
- v0.3.4 is the last release that loads the deleted detector architectures and prediction formats.

### Fixes
About 40 crash and silent-misbehaviour fixes across inference, detector, scorer, data and training resume
(`[training].checkpoint_path` accepts a run folder or packaged `.pth`; warm start uses the checkpoint's registry;
resume no longer re-downloads the base; `validate_session` checks spec rules 4/7/8 and refuses `projected` in
`points3d.pq`).
