"""The pose model: tracktail's `TrackerEncoder` with a pose-shaped query and a per-frame anchor.

(1) The query is DERIVED, not given: query-free keypoints are queried at a scene point
back-projected from the cameras' own crop centres (2D: the crop centre), replaced by a
per-keypoint prior when one is present (`query`: `"prior"` | `"none"`); identity rides in a
dedicated fusion term. (2) What the 3D residual is an offset FROM is a switch
(`gridresid_offset`): `"query"` keeps the native anchor where a real prior anchored it,
`"triangulated"` re-adds the residual to each frame's own triangulation.
"""
from contextlib import contextmanager
import warnings

import torch

from tracktail.model.tracker_encoder import TrackerEncoder

from .anchor import query_anchored, reanchor_per_frame, scene_center, uncalibrated_singleview_anchor
from .encoders import scene_encoder_for
from .lift_head import LiftHead, lift_cameras, static_cameras
from .query_encoder import BOX_ENCODERS, BOX_MODES, WideQueryEncoder
from .scene import SceneEncodingMixin

QUERY_MODES = ('prior', 'none')
QUERY_ENCODERS = ('wide',)
GRIDRESID_OFFSETS = ('query', 'triangulated')


class PoseTrackerEncoder(SceneEncodingMixin, TrackerEncoder):
    def __init__(self, *args, n_keypoints, query='prior', query_encoder='wide',
                 gridresid_offset='query', query_terms=None, box_prompt='none', set_decoder=False,
                 set_queries=None, lift_head=False, lift_head_layers=8, lift_head_width=256,
                 video_encoder_arch='vjepa2', video_encoder_weights='', **kwargs):
        """Build the pose tracker: the stock `TrackerEncoder` with a pose-shaped query encoder.

        Inputs: n_keypoints -- size of the keypoint registry.
                query -- 'prior' (per-keypoint prior + missing-query tokens) or 'none'.
                query_encoder -- 'wide' (the only one left; others raise by name).
                gridresid_offset -- 'query' or 'triangulated' (see `anchor.query_anchored`).
                query_terms -- overrides for the pair of prior terms.
                box_prompt -- 'none', or a `BOX_MODES` box-prompt encoder ('film').
                set_decoder -- add E2, the anchored set decoder (`set_decoder.py`; the v7 2D
                    MoE). False builds no module at all, so the model is byte-identical. "only"
                    is the set-only model (PBM4, the v7 3D set decoder): E2 shares the host's
                    query encoder + decoder and EVERY forward is E2's.
                set_queries -- E2's query count M, DERIVED (never configured): 8 for a 2D
                    root's MoE, 4 for a 3D root's (`set_decoder.set_queries_for`); read back from
                    the run's config / the checkpoint's own `set_decoder.inst` rows.
                lift_head -- the single-view lift head (`lift_head.py`, report 83 §9; see
                    `_lift`); False (the code default: an old run folder builds none) adds no module.
                video_encoder_arch / _weights -- scene backbone (`encoders.ARCHS`) and weights path;
                    `video_encoder_pretrained` false = RANDOM init. Last-n-layers 0 = whole encoder.

        The stock query encoder is replaced with the wide one, built from the same kwargs the
        parent used so it is a drop-in either way. `_shared_scene` starts None (encode per
        forward, the normal path); `share_scene` swaps in a dict. The two query terms DEFAULT to
        following `query`; `query_terms` overrides the pair (pos without patch). Both off under
        "prior" means the encoder ignores `query_coords` entirely -- a declared prior is a silent
        no-op. A box prompt swaps in a `WideQueryEncoder` subclass consuming a per-frame animal
        box as a non-position channel, stashed as `_box_prompt` by `_decode_from_scene`.
        The inference levers `scene_precision`/`camera_batch` default to the historical training
        path; `scripts/infer.py` opts into the measured deployment defaults with
        `set_scene_speed()`.
        """
        assert query in QUERY_MODES, f'query must be one of {QUERY_MODES}, got {query!r}'
        assert query_encoder in QUERY_ENCODERS, \
            f'query_encoder must be one of {QUERY_ENCODERS}, got {query_encoder!r}'
        assert gridresid_offset in GRIDRESID_OFFSETS, \
            f'gridresid_offset must be one of {GRIDRESID_OFFSETS}, got {gridresid_offset!r}'
        assert box_prompt == 'none' or box_prompt in BOX_MODES, \
            f'box_prompt must be "none" or one of {BOX_MODES}, got {box_prompt!r}'
        if not kwargs.get('video_encoder_finetune_last_n_layers', None):
            kwargs['video_encoder_finetune_last_n_layers'] = None
        with scene_encoder_for(video_encoder_arch, kwargs.get('video_encoder_version', 'large'),
                               video_encoder_weights):
            super().__init__(*args, **kwargs)
        self.video_encoder_arch = video_encoder_arch
        self.n_keypoints = n_keypoints
        self.query = query
        self.gridresid_offset = gridresid_offset
        self.box_prompt = box_prompt
        self._shared_scene = None
        self.scene_precision = 'fp32'
        self.camera_batch = False

        old = self.query_encoder
        terms = dict.fromkeys(('query_pos_embedding', 'query_patch_embedding'),
                              query == 'prior')
        terms.update(query_terms or {})
        if query == 'prior':
            assert any(terms.values()), (
                'query = "prior" with both query terms off: the encoder would ignore '
                '`query_coords` entirely and the prior would be a no-op. Set at least one of '
                'query_pos_embedding / query_patch_embedding, or use query = "none".')
        else:
            assert not any(terms.values()), (
                f'query = "none" supplies no prior, so {[k for k, v in terms.items() if v]} '
                'would be constant no-query tokens feeding dead gate inputs for the whole run.')
        enc_cls = BOX_ENCODERS.get(box_prompt, WideQueryEncoder)
        self.query_encoder = enc_cls(
            dim=self.latent_dim, embed_dim=old.embed_dim, decoder_dim=old.decoder_dim,
            n_frames=old.n_frames, max_freq=old.max_freq, patch_size=old.patch_size,
            principal_point_embedding=old.principal_point_embedding,
            intrinsic_embedding=old.intrinsic_embedding,
            time_embed_mode=old.time_embed_mode, n_keypoints=n_keypoints, **terms)
        print(f'query encoder: wide{"" if box_prompt == "none" else "+box:" + box_prompt}, '
              f'dim {self.latent_dim}, {self.query_encoder.n_fusion_terms} terms '
              f'({", ".join(self.query_encoder.term_names())})')
        self.set_decoder = None
        if set_decoder == 'only':
            from .set_decoder import SetDecoder
            self.set_decoder = SetDecoder(self, shared=True, queries=set_queries)
            print(f'set decoder ONLY (PBM4): {self.set_decoder.M} queries, {self.set_decoder.NA} '
                  'box-anchored, on the host decoder; every forward is the set decoder\'s')
        elif set_decoder:
            from .set_decoder import NA, SetDecoder
            assert box_prompt != 'none', ('set_decoder needs a box model: E1, the expert the shared '
                                          'encoder trains on, is the box-FiLM decoder')
            self.set_decoder = SetDecoder(self, queries=set_queries)
            print(f'set decoder (E2): {self.set_decoder.M} queries, {NA} box-anchored, on '
                  'detached scene tokens')
        self.lift_head = None
        self.lift_deploy = True
        if lift_head:
            self.lift_head = LiftHead(n_keypoints, width=int(lift_head_width),
                                      layers=int(lift_head_layers))
            print(f'lift head: {int(lift_head_layers)} layers x {int(lift_head_width)}, 2D-only '
                  'tokens; single-camera 3D output')

    def _forward_window(self, views_norm, *args, **kwargs):
        """Route scene encodes through the local split or reuse caller-provided features."""
        shared = self._shared_scene
        supplied = kwargs.get('scene_features')
        if shared is not None and (not kwargs.get('kpt_chunk') or 'f' in shared or
                                   supplied is not None):
            if 'f' not in shared:
                shared['f'] = supplied if supplied is not None else self.encode_scene(views_norm)
            kwargs.pop('kpt_chunk', None)
            kwargs.pop('scene_features', None)
            return super()._forward_window(views_norm, *args, **kwargs,
                                           scene_features=shared['f'])
        if supplied is None:
            kwargs['scene_features'] = self.encode_scene(views_norm)
        return super()._forward_window(views_norm, *args, **kwargs)

    def _decode_from_scene(self, scene_features, views_norm, coords, *args, **kwargs):
        """Hand the query encoder the keypoint slice belonging to THIS chunk. Ids must not ride
        the `occlusion` channel (the stock encoder clamps it into [0, 2]), so the slices are
        done here, tracked by a running cursor `forward` asserts lands exactly on K. The box is
        PER FRAME, not per keypoint, so it is not sliced by the chunk cursor -- the encoder
        gathers it onto the query axis by target_time.
        """
        k0, n = self._kpt_cursor, coords.shape[1]
        self.query_encoder._kpt_ids = self._kpt_ids_all[:, k0:k0 + n]
        self.query_encoder._query_ok = self._query_ok_all[:, k0:k0 + n]
        self.query_encoder._box_prompt = getattr(self, '_box_prompt_all', None)
        self._kpt_cursor = k0 + n
        return super()._decode_from_scene(scene_features, views_norm, coords, *args, **kwargs)

    def forward(self, views, kpt_ids, camera_group, mode, set_inputs=None, **kw):
        """Run `_forward` at the input's actual pixel extent: `image_size` is baked into the
        weights (a pad target, a weight shape, and the input extent), and only the third is
        wrong for a smaller input -- 0.3.5 splits it out as `input_size=`.

        `set_inputs` (a model with a set decoder only) runs the two-expert forward,
        `set_decoder.moe_forward`; None is the plain path, untouched -- except for a set-only
        model, whose every forward is E2's (`set_decoder.only_forward`; None = no anchors).
        """
        px = max(int(c['size'].max()) for c in camera_group)
        out = self._route(views, kpt_ids, camera_group, mode, set_inputs, px, kw)
        return self._lift(out, kpt_ids, camera_group, mode)

    def _lift(self, out, kpt_ids, camera_group, mode):
        """Add the lift head's `lift_cam` / `lift_world` (C,B,T,K,3) to a 3D output.

        It reads the output's `2d_pred` AFTER the expert routing: in MoE training that is E1's 2D
        (the expert the stock 3D loss and the shared encoder train on; E2 trains by its set loss),
        at deploy the routed / mixed 2D that `points2d.pq` records. Training: every 3D forward on a
        static rig. Eval: only a ONE-camera forward with `lift_deploy` set, where `coords_pred`
        becomes the head's world output; a multiview eval forward never runs the head, so its
        output is bit-identical to a model without one.
        """
        head = self.lift_head
        if (head is None or mode != '3d' or not isinstance(out, dict) or '2d_pred' not in out
                or not static_cameras(camera_group)):
            return out
        sd = self.set_decoder
        if self.training and sd is not None and sd.shared:
            return self._lift_set(out, kpt_ids, camera_group)
        if not self.training and (len(camera_group) != 1 or not self.lift_deploy):
            return out
        xc, xw = lift_cameras(head, out['2d_pred'], kpt_ids, camera_group)
        out = dict(out)
        out['lift_cam'], out['lift_world'] = xc, xw
        if not self.training:
            out['coords_pred'] = xw[0].to(out['coords_pred'].dtype)
        return out

    def _lift_set(self, out, kpt_ids, camera_group):
        """A set-only (PBM4) TRAINING forward: lift every query of the full E2 output on its own.

        Its loss is `set_loss` alone, the stock loss on all M*K tokens against per-query
        (Hungarian-matched) targets, so the head's `lift_cam` rides in `out['set']['out']` as
        (C,B*M,T,K,3) with `lift_groups` = M, and `PoseLoss` regroups those targets the same way.
        Query q owns tokens q*K..(q+1)*K-1. The query-0 slice is left alone (nothing scores it).
        """
        st = out.get('set')
        if st is None or '2d_pred' not in st['out']:
            return out
        o2, M, K = st['out'], int(st['pres'].shape[-1]), int(st['K'])
        p = o2['2d_pred']
        C, B, T = p.shape[:3]
        p = p.reshape(C, B, T, M, K, 2).permute(0, 1, 3, 2, 4, 5).reshape(C, B * M, T, K, 2)
        xc, _ = lift_cameras(self.lift_head, p, kpt_ids.repeat_interleave(M, 0), camera_group)
        out = dict(out)
        out['set'] = dict(st, out=dict(o2, lift_cam=xc, lift_groups=M))
        return out

    def _route(self, views, kpt_ids, camera_group, mode, set_inputs, px, kw):
        """The expert routing of `forward` (plain, MoE or set-only)."""
        sd = self.set_decoder
        if sd is not None and sd.shared:
            from .set_decoder import only_forward
            kw.pop('box_prompt', None)
            kw.pop('kpt_chunk', None)
            return only_forward(self, views, kpt_ids, camera_group, mode, set_inputs,
                                input_size=px, **kw)
        if set_inputs is not None:
            assert self.set_decoder is not None, 'set_inputs given to a model without a set decoder'
            from .set_decoder import moe_forward
            return moe_forward(self, views, kpt_ids, camera_group, mode, set_inputs,
                               input_size=px, **kw)
        return self._forward(views, kpt_ids, camera_group, mode, input_size=px, **kw)

    def _forward(self, views, kpt_ids, camera_group, mode, kpt_prior=None, prompt_time=None,
                 kpt_chunk=None, box_prompt=None, input_size=None, scene_features=None):
        """The forward pass, with the derived query, the query-validity mask, and the 2D/3D
        branch post-processing.

        Args:
            views: list of (B,T,H,W,3) float32 in [0,1], one per camera
            kpt_ids: (B,K) long -- GLOBAL registry ids, not positions
            camera_group: list of tracktail camera dicts, one per view
            mode: '2d' | '3d' -- a property of the SAMPLED session, not of the run (one run
                mixes both)
            kpt_prior: (B,K,R) or None; NaN where a keypoint has none. Ignored under
                `query == "none"`.
            prompt_time: (B,K) int or None -- the frame each prior describes
            kpt_chunk: decode in slices of this size, reusing one scene encode (INFERENCE ONLY)

        The loader hands over uint8 (4x fewer bytes to queue and pin); the divide to [0,1]
        happens here after the transfer, where it is free. In 2D there is ONE camera and the
        query is a PIXEL: the library asserts len(views) == 1 for R==2 and uses its 2D head bank.

        The query-validity mask comes from the PRIOR's own finiteness, not `coords_q` (what
        the no-query tokens key off); stashed at FULL K with the box prompt, both handed to
        `_decode_from_scene`. The prompt frame is INT and CLAMPED (a torch.gather index): a
        stale prompt clamps to 0; a KEYPOINT WITH NO PRIOR HAS NO QUERY TIME (time terms
        carry no no-query token), so `prompt_dropout` NaNs the prior but leaves `prompt_t` set.

        The kpt-cursor assertion runs after the call, not in the `finally`; the stash is
        always cleared (a leak would apply one item's ids to the next forward). In 2D the
        grid head decodes ABSOLUTE pixel bins (`coords_pred` in PIXELS); a one-camera 3D
        sample keeps the query-anchored residual.
        """
        assert mode in ('2d', '3d'), mode
        B, K = kpt_ids.shape
        n_cams = len(views)
        device = views[0].device
        views = [v.float().div_(255) if v.dtype == torch.uint8 else v for v in views]
        prior = None if self.query == 'none' or kpt_prior is None else kpt_prior.to(device).float()

        if mode == '2d':
            assert n_cams == 1, f'2D mode is single-camera; got {n_cams}'
            size = camera_group[0]['size'].to(device).float()
            coords_q = (size * 0.5).view(1, 1, 2).expand(B, K, 2).contiguous()
        else:
            assert n_cams >= 1, 'need at least one camera'
            center = scene_center(camera_group).to(device)
            cam = camera_group[0]
            if (n_cams == 1 and not self.training
                    and cam.get('calibrated', True) is False and cam['ext'].ndim == 2):
                center = uncalibrated_singleview_anchor(cam).to(device=device, dtype=torch.float32)
                if not getattr(self, '_warned_singleview_scale_fallback', False):
                    warnings.warn(
                        'uncalibrated single-view 3D inference: using a one-unit camera-ray '
                        'anchor to keep cube_scale finite; resulting XYZ is normalized and NOT '
                        'metric', RuntimeWarning, stacklevel=2)
                    self._warned_singleview_scale_fallback = True
            coords_q = center.view(1, 1, 3).expand(B, K, 3).contiguous()

        if prior is not None:
            assert prior.shape == (B, K, coords_q.shape[-1]), \
                f'kpt_prior {tuple(prior.shape)} != {(B, K, coords_q.shape[-1])}'
            coords_q = torch.where(torch.isfinite(prior), prior, coords_q).contiguous()

        query_ok = (torch.isfinite(prior).all(-1) if prior is not None
                    else torch.zeros((B, K), dtype=torch.bool, device=device))
        self._query_ok_all = query_ok
        self._kpt_ids_all = kpt_ids.to(device).long()
        self._box_prompt_all = None if box_prompt is None else box_prompt.to(device).float()
        self._kpt_cursor = 0

        if prompt_time is None or self.query == 'none':
            qt = torch.zeros((B, K), dtype=torch.int64, device=device)
        else:
            T_win = int(views[0].shape[1])
            qt = prompt_time.to(device).round().long().clamp_(0, T_win - 1).to(torch.int64)
            assert qt.shape == (B, K), f'prompt_time {tuple(qt.shape)} != {(B, K)}'
            qt = torch.where(query_ok, qt, torch.zeros_like(qt))

        try:
            out = super().forward(views, coords_q, camera_group, query_times=qt,
                                  occlusion=None, kpt_chunk=kpt_chunk, input_size=input_size,
                                  scene_features=scene_features)
            assert self._kpt_cursor == K, (
                f'{self._kpt_cursor} of {K} keypoints were decoded; _decode_from_scene is not '
                'being called once per chunk in order, so the id slices are unreliable')
        finally:
            self._query_ok_all = self._kpt_ids_all = None
            self._kpt_cursor = 0
            self._box_prompt_all = None
            self.query_encoder._query_ok = None
            self.query_encoder._kpt_ids = None
            self.query_encoder._box_prompt = None

        if mode == '2d':
            out = dict(out)
            out['coords_pred'] = out['2d_pred'][0]
            return out
        if self.gridresid_offset == 'query':
            return query_anchored(out, query_ok)
        if out.get('3d_pred_triangulate') is None:
            return out
        return reanchor_per_frame(out, coords_q)


@contextmanager
def share_scene(model, scene_features=None):
    """Reuse scene features across same-window forwards, optionally supplied by a joint caller.

    The pixels must be identical (the caller owns that precondition, hence one-window scope).
    Only the encode is shared -- geometry derives from `coords_q`, which the prior changes, so
    every forward still runs its own decoder.
    """
    prev = model._shared_scene
    model._shared_scene = {} if scene_features is None else {'f': scene_features}
    try:
        yield model
    finally:
        model._shared_scene = prev


def share_video_encoder_if_identical(pose_model, scorer_model):
    """Tie the raw scene encoders only when every checkpoint tensor is exactly equal.

    Models may be on different devices (the scorer is loaded on CPU to avoid a duplicate encoder
    peak on GPU); tensors are compared one at a time on CPU. On mismatch, leave both modules
    independent and return False so inference can encode each model separately.
    """
    pose_state = pose_model.scene_encoder.encoder.state_dict()
    scorer_state = scorer_model.scene_encoder.encoder.state_dict()
    if pose_state.keys() != scorer_state.keys():
        return False
    for key, pose_tensor in pose_state.items():
        scorer_tensor = scorer_state[key]
        if pose_tensor.shape != scorer_tensor.shape or pose_tensor.dtype != scorer_tensor.dtype:
            return False
        if pose_tensor.device != scorer_tensor.device:
            equal = torch.equal(pose_tensor.detach().cpu(), scorer_tensor.detach().cpu())
        else:
            equal = torch.equal(pose_tensor, scorer_tensor)
        if not equal:
            return False
    scorer_model.scene_encoder.encoder = pose_model.scene_encoder.encoder
    return True


def build_model(model_cfg: dict, n_keypoints: int, cls=PoseTrackerEncoder, **extra) -> PoseTrackerEncoder:
    """`[model]` splatted into the constructor, with this repo's keys pulled out and checked first.

    `cls`/`**extra` exist for `scorer.build_scorer` (a `PoseScorer` and its head kwargs), so every
    refusal below is shared rather than copied. `gridresid_offset` has NO DEFAULT: its two values
    are different architectures with identical tensor shapes, so loading under the wrong one
    produces numbers, not an exception (a pre-key run folder states it via
    `load_run(model_overrides=...)` / `--gridresid-offset`). `output_mode` must be `gridresid`
    (both offsets assume a query-anchored residual; the library default `direct` is not);
    `mode_3d` and `use_volume_embedding` would be silently ignored, so they are refused.
    `n_keypoints` is derived from the registry, never configured.
    """
    cfg = dict(model_cfg)
    query = cfg.pop('query', 'prior')
    enc = cfg.pop('query_encoder', 'wide')
    if enc == 'pose':
        raise SystemExit(
            'query_encoder = "pose" was removed: no shipped config selected it and `wide` won '
            'every unanchored arm on record. Set query_encoder = "wide" (or drop the key).')
    if 'gridresid_offset' not in cfg:
        raise KeyError(
            "[model].gridresid_offset is required, not defaulted: 'query' anchors the 3D residual "
            "on the query point for the whole window and 'triangulated' re-anchors it on each "
            'frame\'s own triangulation. Same shapes, same losses, different architecture -- so a '
            'checkpoint trained under one and loaded under the other is wrong without ever '
            'raising. Set it in the config, or for a run folder written before this key existed '
            'pass --gridresid-offset (scripts/infer.py) / load_run(model_overrides=...) to state '
            'which one those weights were trained with.')
    offset = cfg.pop('gridresid_offset')
    query_terms = {k: bool(cfg.pop(k)) for k in
                   ('query_pos_embedding', 'query_patch_embedding') if k in cfg}
    box_prompt = cfg.pop('box_prompt', 'none')
    set_decoder = cfg.pop('set_decoder', False)
    set_queries = cfg.pop('set_queries', None)
    cfg.pop('moe_route', None)
    lift = {k: cfg.pop(k) for k in ('lift_head', 'lift_head_layers', 'lift_head_width') if k in cfg}
    if lift.get('lift_head') not in (None, False, True):
        raise SystemExit(f'[model].lift_head must be true or false; got {lift["lift_head"]!r}')
    if set_decoder not in (False, True, 'only'):
        raise SystemExit(f'[model].set_decoder must be false, true (the v7 2D MoE) or "only" (the '
                         f'v7 3D set decoder, PBM4); got {set_decoder!r}')
    if box_prompt == 'term':
        raise SystemExit(
            'box_prompt = "term" was removed: no shipped config selected it and `film` matched or '
            'beat it. Set box_prompt = "film" (or "none").')
    cfg.pop('n_keypoints', None)

    output_mode = cfg.setdefault('output_mode', 'gridresid')
    assert output_mode == 'gridresid', (
        f'output_mode = {output_mode!r} is not supported: both gridresid_offset modes assume the '
        'library anchored the residual on the query, which it only does for "gridresid". Under '
        'an absolute mode "query" discards a valid prediction at every unprompted point and '
        '"triangulated" re-anchors a prediction that was never query-anchored. '
        'Set output_mode = "gridresid".')

    mode_3d = cfg.setdefault('mode_3d', 'encoder')
    assert mode_3d == 'encoder', (
        f'mode_3d = {mode_3d!r} is not supported: build_model always constructs a '
        'PoseTrackerEncoder, so any other value would be silently ignored rather than honoured.')

    assert not cfg.get('use_volume_embedding'), (
        'use_volume_embedding is not supported: the encoder builds no volume term, so the value '
        'would be silently ignored. Set use_volume_embedding = false or drop the key.')

    return cls(n_keypoints=n_keypoints, query=query, query_encoder=enc,
               gridresid_offset=offset, query_terms=query_terms,
               box_prompt=box_prompt, set_decoder=set_decoder, set_queries=set_queries,
               **lift, **cfg, **extra)


