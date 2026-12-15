"""Alternative scene encoders for the pose-encoder ladder.

The stock `TrackerEncoder` builds its scene encoder from V-JEPA 2.1 only (`SceneRepresentation`
calls `vjepa2_1_vit_*_384`). The ladder compares it with other backbones, each an `nn.Module` with the small interface `SceneRepresentation` reads off the V-JEPA encoder:

    embed_dim, patch_size, tubelet_size, return_hierarchical, use_activation_checkpointing,
    blocks (a ModuleList, sliced by `video_encoder_finetune_last_n_layers`),
    forward((B, C, T, H, W)) -> (B, gT * gH * gW, D), time-major

and `scene_encoder_for(arch, ...)` swaps the V-JEPA factory for them while the parent builds.

Architectures (`[model].video_encoder_arch`):

    vjepa2        the default, untouched (tracktail's V-JEPA 2.1 ViT).
    vjepa2-orig   the original V-JEPA 2 ViT-L (not 2.1): the same tracktail ViT (RoPE, tubelet 2,
                  hierarchical taps) built for 256 px, pretrained from the `vitl.pt` encoder. The
                  checkpoint's final `norm` initialises the last hierarchical norm; the other three, which
                  only exist in 2.1, keep their identity init.
    dinov3-image  DINOv3 ViT-L/16, every frame encoded independently (tubelet 1).
    dinov3-video  DINOv3 ViT-L/16 inflated to video: Conv3d (2, 16, 16) patch embed (the 2-D
                  kernel replicated over time and divided by 2), joint space-time attention with the
                  spatial RoPE tiled over time, a learned temporal embedding (zero at pretrained
                  init), tubelet 2.
    resnet50      torchvision ResNet-50, layer4 dilated to stride 16, per frame (tubelet 1).
    cspnext-m     RTMPose's CSPNeXt-m backbone (pure torch, mmpose key names), stage 4 kept at
                  stride 16, per frame (tubelet 1).

Initialisation. `video_encoder_pretrained = false` builds the architecture with its own fresh random
init and loads NOTHING (this is what an empty init means; `video_encoder_weights` is ignored).
`true` loads the architecture's pretrained weights from `video_encoder_weights` when given, else
from the default location listed in `DEFAULT_WEIGHTS`. Random init uses the global torch RNG, so
`torch.manual_seed(n)` before the build reproduces it.

Image-style backbones (ResNet, CSPNeXt) are not hierarchical: set `video_encoder_hierarchical = false`.
"""
import contextlib
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt
from torch import nn

ARCHS = ('vjepa2', 'vjepa2-orig', 'dinov3-image', 'dinov3-video', 'resnet50', 'cspnext-m')
IMAGENET_ARCHS = ('dinov3-image', 'dinov3-video', 'resnet50', 'cspnext-m')

# Where `video_encoder_pretrained = true` finds weights when `video_encoder_weights` is empty.
# Environment variables win; the file names are the upstream ones so a torch hub cache works.
DEFAULT_WEIGHTS = {
    'vjepa2-orig': ('VJEPA2_VITL_WEIGHTS', 'vitl.pt', 'https://dl.fbaipublicfiles.com/vjepa2/vitl.pt'),
    'dinov3-image': ('DINOV3_VITL16_WEIGHTS', 'dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth', None),
    'dinov3-video': ('DINOV3_VITL16_WEIGHTS', 'dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth', None),
    'resnet50': ('RESNET50_WEIGHTS', 'resnet50-0676ba61.pth',
                 'https://download.pytorch.org/models/resnet50-0676ba61.pth'),
    'cspnext-m': ('RTMPOSE_M_WEIGHTS',
                  'rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.pth',
                  'https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/'
                  'rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.pth'),
}

# ViT sizes by `video_encoder_version` (DINOv3 only ships a ViT-L here; 'base' is random-init only).
DINO_SPECS = {
    'large': dict(embed_dim=1024, depth=24, num_heads=16),
    'base': dict(embed_dim=768, depth=12, num_heads=12),
}


def resolve_weights(arch, weights=''):
    """Path of the pretrained checkpoint for `arch` (explicit `weights` first, then the defaults)."""
    if weights:
        path = Path(weights).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f'video_encoder_weights = {str(weights)!r} is not a file')
        return path
    env, name, url = DEFAULT_WEIGHTS[arch]
    if os.environ.get(env):
        return Path(os.environ[env]).expanduser()
    hub = Path(torch.hub.get_dir()) / 'checkpoints'
    if (hub / name).is_file():
        return hub / name
    if url is None:
        raise FileNotFoundError(
            f'{arch} pretrained weights not found: set video_encoder_weights, or ${env}, or put '
            f'{name} in {hub} (DINOv3 weights are licence-gated: request them from Meta / '
            f'huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)')
    return _download(url, hub / name)


def _download(url, dest):
    """Fetch `url` to `dest`."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    torch.hub.download_url_to_file(url, str(dest), progress=False)
    return dest


class _SceneBackbone(nn.Module):
    """Interface shared by the adapters (see the module docstring)."""
    patch_size = 16
    tubelet_size = 1

    def __init__(self):
        """Build the module."""
        super().__init__()
        self.return_hierarchical = False
        self.use_activation_checkpointing = False

    def _run(self, fn, *args):
        """Run `fn` under activation checkpointing when it is enabled."""
        if self.use_activation_checkpointing and torch.is_grad_enabled():
            return ckpt.checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)


# --------------------------------------------------------------------------- DINOv3 ViT-L/16

class _Rope(nn.Module):
    """DINOv3's axial 2-D RoPE (`rope_embed.periods` is a checkpoint buffer; base 100)."""

    def __init__(self, head_dim, base=100.0):
        """Build the module."""
        super().__init__()
        self.head_dim = head_dim
        self.base = base
        self.register_buffer('periods', self._periods(), persistent=True)

    def _periods(self):
        """RoPE periods."""
        d = self.head_dim
        return self.base ** (2 * torch.arange(d // 4, dtype=torch.float32) / (d // 2))

    def forward(self, gh, gw, device):
        """Run the module."""
        ch = (torch.arange(0.5, gh, device=device, dtype=torch.float32) / gh)
        cw = (torch.arange(0.5, gw, device=device, dtype=torch.float32) / gw)
        coords = torch.stack(torch.meshgrid(ch, cw, indexing='ij'), -1).flatten(0, 1) * 2.0 - 1.0
        ang = 2 * math.pi * coords[:, :, None] / self.periods[None, None, :].to(device)
        ang = ang.flatten(1, 2).tile(2)
        return ang.sin(), ang.cos()


def _rope_apply(x, sin, cos):
    """Apply rotary embedding (sin, cos) to the patch tokens of `x`."""
    x1, x2 = x.chunk(2, dim=-1)
    return x * cos + torch.cat([-x2, x1], -1) * sin


class _MaskedQKV(nn.Linear):
    """`qkv` with DINOv3's `bias_mask` buffer (zeroes the k bias; NaN-free after init)."""

    def __init__(self, dim):
        """Build the module."""
        super().__init__(dim, dim * 3, bias=True)
        mask = torch.ones(dim * 3)
        mask[dim:2 * dim] = 0
        self.register_buffer('bias_mask', mask)

    def forward(self, x):
        """Run the module."""
        return F.linear(x, self.weight, self.bias * self.bias_mask.to(self.bias.dtype))


class _Attn(nn.Module):
    def __init__(self, dim, heads):
        """Build the module."""
        super().__init__()
        self.heads = heads
        self.qkv = _MaskedQKV(dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, rope):
        """`rope` is (sin, cos) for the patch tokens; the prefix tokens (cls, storage) get none."""
        B, N, C = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.heads, C // self.heads).unbind(2)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        sin, cos = rope
        pre = N - sin.shape[0]
        dt = q.dtype
        q = torch.cat([q[:, :, :pre], _rope_apply(q[:, :, pre:].float(), sin, cos).to(dt)], 2)
        k = torch.cat([k[:, :, :pre], _rope_apply(k[:, :, pre:].float(), sin, cos).to(dt)], 2)
        out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, C)
        return self.proj(out)


class _Mlp(nn.Module):
    def __init__(self, dim):
        """Build the module."""
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * 4)
        self.fc2 = nn.Linear(dim * 4, dim)

    def forward(self, x):
        """Run the module."""
        return self.fc2(F.gelu(self.fc1(x)))


class _LayerScale(nn.Module):
    def __init__(self, dim):
        """Build the module."""
        super().__init__()
        self.gamma = nn.Parameter(torch.full((dim,), 1e-5))

    def forward(self, x):
        """Run the module."""
        return x * self.gamma


class _DinoBlock(nn.Module):
    def __init__(self, dim, heads):
        """Build the module."""
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-5)
        self.attn = _Attn(dim, heads)
        self.ls1 = _LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-5)
        self.mlp = _Mlp(dim)
        self.ls2 = _LayerScale(dim)

    def forward(self, x, sin, cos):
        """Run the module."""
        x = x + self.ls1(self.attn(self.norm1(x), (sin, cos)))
        return x + self.ls2(self.mlp(self.norm2(x)))


class DinoV3Encoder(_SceneBackbone):
    """DINOv3 ViT (reimplemented to the official state-dict keys) as a per-frame or video encoder.

    The tokens the parent consumes are the patch tokens only (cls + 4 storage tokens attend but
    are dropped), after the final norm: the same contract as the V-JEPA encoder's output.
    """
    n_storage = 4
    max_tubelets = 32

    def __init__(self, video=False, embed_dim=1024, depth=24, num_heads=16, patch_size=16):
        """Build the module."""
        super().__init__()
        self.video = video
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.tubelet_size = 2 if video else 1
        self.depth = depth
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.storage_tokens = nn.Parameter(torch.zeros(1, self.n_storage, embed_dim))
        self.register_buffer('mask_token', torch.zeros(1, embed_dim))
        self.patch_embed = nn.Module()
        k = (2, patch_size, patch_size) if video else (patch_size, patch_size)
        self.patch_embed.proj = (nn.Conv3d if video else nn.Conv2d)(
            3, embed_dim, kernel_size=k, stride=k)
        self.rope_embed = _Rope(embed_dim // num_heads)
        self.blocks = nn.ModuleList(_DinoBlock(embed_dim, num_heads) for _ in range(depth))
        self.norm = nn.LayerNorm(embed_dim, eps=1e-5)
        self.temporal_embed = (nn.Parameter(torch.zeros(1, self.max_tubelets, 1, embed_dim))
                               if video else None)
        self.hier_layers = [depth // 4 * (i + 1) - 1 for i in range(4)]
        self.level_norms = nn.ModuleList(nn.LayerNorm(embed_dim, eps=1e-5) for _ in range(3))
        self.init_random()

    def init_random(self):
        """DINOv3's own `init_weights`: trunc-normal(0.02) linears, layer-scale 1e-5, N(0, 0.02) tokens."""
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.storage_tokens, std=0.02)
        self.rope_embed.periods.copy_(self.rope_embed._periods())
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                m.reset_parameters()
            elif isinstance(m, _LayerScale):
                nn.init.constant_(m.gamma, 1e-5)
        self.patch_embed.proj.reset_parameters()
        if self.temporal_embed is not None:
            nn.init.trunc_normal_(self.temporal_embed, std=0.02)

    def load_pretrained(self, path):
        """Load the architecture's pretrained weights from `path` (strict)."""
        sd = torch.load(path, map_location='cpu', weights_only=True)
        w = sd['patch_embed.proj.weight']
        if self.video:
            sd['patch_embed.proj.weight'] = w[:, :, None].repeat(1, 1, 2, 1, 1) / 2
        missing, unexpected = self.load_state_dict(sd, strict=False)
        extra = {'temporal_embed'} | {k for k in self.state_dict() if k.startswith('level_norms.')}
        bad = [k for k in missing if k not in extra]
        if bad or unexpected:
            raise RuntimeError(f'DINOv3 checkpoint mismatch: missing {bad[:5]}, '
                               f'unexpected {list(unexpected)[:5]}')
        with torch.no_grad():
            if self.temporal_embed is not None:
                self.temporal_embed.zero_()
            for ln in self.level_norms:
                ln.load_state_dict(self.norm.state_dict())

    def forward(self, x):
        """Run the module."""
        B, C, T, H, W = x.shape
        gh, gw = H // self.patch_size, W // self.patch_size
        if self.video:
            tok = self.patch_embed.proj(x)  
            tok = tok.permute(0, 2, 3, 4, 1)
            Tt = tok.shape[1]
            te = self.temporal_embed[:, :, 0]
            if Tt > te.shape[1]:
                te = F.interpolate(te.transpose(1, 2), size=Tt, mode='linear',
                                   align_corners=False).transpose(1, 2)
            tok = tok + te[:, :Tt, None, None, :]
            tok = tok.reshape(B, Tt * gh * gw, -1)
            reps = Tt
        else:
            tok = self.patch_embed.proj(x.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W))
            tok = tok.flatten(2).transpose(1, 2)
            reps = 1
        n = tok.shape[0]
        prefix = torch.cat([self.cls_token.expand(n, -1, -1),
                            self.storage_tokens.expand(n, -1, -1)], 1)
        h = torch.cat([prefix, tok], 1)
        sin, cos = self.rope_embed(gh, gw, h.device)
        sin, cos = sin.repeat(reps, 1), cos.repeat(reps, 1)
        npre = prefix.shape[1]
        outs = []
        for i, blk in enumerate(self.blocks):
            h = self._run(blk, h, sin, cos)
            if self.return_hierarchical and i in self.hier_layers[:3]:
                outs.append(self.level_norms[self.hier_layers.index(i)](h[:, npre:]))
        out = self.norm(h[:, npre:])
        if self.return_hierarchical:
            out = torch.cat(outs + [out], -1)
        if not self.video:
            out = out.reshape(B, T * gh * gw, out.shape[-1])
        return out


# --------------------------------------------------------------------------- BatchNorm CNNs

class _ConvBackbone(_SceneBackbone):
    """Per-frame CNN backbones: frames are folded into the batch, tubelet 1, patch 16."""

    def _bns(self):
        """Every BatchNorm in the module."""
        return [m for m in self.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]

    def _freeze_bn_stats(self):
        """Keep BatchNorm running stats fixed while its affine params are frozen."""
        if self.training:
            for m in self._bns():
                if not m.weight.requires_grad:
                    m.eval()

    def tokens(self, feat, B, T):
        """Flatten a (B*T, C, h, w) map to time-major tokens (B, T*h*w, C)."""
        return feat.reshape(B, T, feat.shape[1], -1).permute(0, 1, 3, 2).reshape(B, -1, feat.shape[1])


class ResNet50Encoder(_ConvBackbone):
    def __init__(self):
        """Build the module."""
        super().__init__()
        import torchvision
        net = torchvision.models.resnet50(weights=None, replace_stride_with_dilation=[False, False, True])
        self.embed_dim = 2048
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layers = nn.ModuleList([net.layer1, net.layer2, net.layer3, net.layer4])

    @property
    def blocks(self):
        """The units `video_encoder_finetune_last_n_layers` slices."""
        return [b for layer in self.layers for b in layer]

    def load_pretrained(self, path):
        """Load the architecture's pretrained weights from `path` (strict)."""
        import torchvision
        sd = torch.load(path, map_location='cpu', weights_only=True)
        net = torchvision.models.resnet50(weights=None, replace_stride_with_dilation=[False, False, True])
        net.load_state_dict(sd)
        self.stem.load_state_dict(nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool).state_dict())
        for mine, theirs in zip(self.layers, (net.layer1, net.layer2, net.layer3, net.layer4)):
            mine.load_state_dict(theirs.state_dict())

    def forward(self, x):
        """Run the module."""
        B, C, T, H, W = x.shape
        self._freeze_bn_stats()
        h = self.stem(x.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W))
        for layer in self.layers:
            for blk in layer:
                h = self._run(blk, h)
        return self.tokens(h, B, T)


class _Conv(nn.Module):
    def __init__(self, cin, cout, k=3, stride=1, groups=1):
        """Build the module."""
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, stride, k // 2, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(cout, eps=1e-5, momentum=0.1)

    def forward(self, x):
        """Run the module."""
        return F.silu(self.bn(self.conv(x)))


class _DWSep(nn.Module):
    def __init__(self, cin, cout, k=5):
        """Build the module."""
        super().__init__()
        self.depthwise_conv = _Conv(cin, cin, k, groups=cin)
        self.pointwise_conv = _Conv(cin, cout, 1)

    def forward(self, x):
        """Run the module."""
        return self.pointwise_conv(self.depthwise_conv(x))


class _CSPNeXtBlock(nn.Module):
    def __init__(self, c, identity):
        """Build the module."""
        super().__init__()
        self.conv1 = _Conv(c, c, 3)
        self.conv2 = _DWSep(c, c, 5)
        self.identity = identity

    def forward(self, x):
        """Run the module."""
        y = self.conv2(self.conv1(x))
        return x + y if self.identity else y


class _ChannelAttention(nn.Module):
    def __init__(self, c):
        """Build the module."""
        super().__init__()
        self.fc = nn.Conv2d(c, c, 1)

    def forward(self, x):
        """Run the module."""
        return x * F.hardsigmoid(self.fc(F.adaptive_avg_pool2d(x, 1)))


class _CSPLayer(nn.Module):
    def __init__(self, cin, cout, n, identity):
        """Build the module."""
        super().__init__()
        mid = int(cout * 0.5)
        self.main_conv = _Conv(cin, mid, 1)
        self.short_conv = _Conv(cin, mid, 1)
        self.final_conv = _Conv(2 * mid, cout, 1)
        self.blocks = nn.Sequential(*[_CSPNeXtBlock(mid, identity) for _ in range(n)])
        self.attention = _ChannelAttention(2 * mid)

    def forward(self, x):
        """Run the module."""
        y = torch.cat([self.blocks(self.main_conv(x)), self.short_conv(x)], 1)
        return self.final_conv(self.attention(y))


class _SPPF(nn.Module):
    def __init__(self, c, k=5):
        """Build the module."""
        super().__init__()
        self.conv1 = _Conv(c, c // 2, 1)
        self.conv2 = _Conv(c // 2 * 4, c, 1)
        self.k = k

    def forward(self, x):
        """Run the module."""
        x = self.conv1(x)
        def p(t):
            """Run."""
            return F.max_pool2d(t, self.k, 1, self.k // 2)

        y1 = p(x)
        y2 = p(y1)
        return self.conv2(torch.cat([x, y1, y2, p(y2)], 1))


class CSPNeXtEncoder(_ConvBackbone):
    """CSPNeXt-m (P5, deepen 0.67, widen 0.75, channel attention, SiLU): RTMPose-m's backbone.

    Stage 4's stride-2 conv is kept at stride 1 so the output is stride 16 like the ViTs (the
    weights are unchanged; only the sampling grid is denser). `blocks` is the five units
    (stem + 4 stages), so `video_encoder_finetune_last_n_layers` must be <= 5 or unset.
    """

    def __init__(self, deepen=0.67, widen=0.75):
        """Build the module."""
        super().__init__()
        ch = [int(c * widen) for c in (64, 128, 256, 512, 1024)]
        reps = [max(round(n * deepen), 1) for n in (3, 6, 6, 3)]
        self.embed_dim = ch[4]
        self.stem = nn.Sequential(_Conv(3, ch[0] // 2, 3, 2), _Conv(ch[0] // 2, ch[0] // 2, 3),
                                  _Conv(ch[0] // 2, ch[0], 3))
        stages = []
        for i in range(4):
            last = i == 3
            layers = [_Conv(ch[i], ch[i + 1], 3, 1 if last else 2)]
            if last:
                layers.append(_SPPF(ch[4]))
            layers.append(_CSPLayer(ch[i + 1], ch[i + 1], reps[i], identity=not last))
            stages.append(nn.Sequential(*layers))
        self.stage1, self.stage2, self.stage3, self.stage4 = stages

    @property
    def blocks(self):
        """The units `video_encoder_finetune_last_n_layers` slices."""
        return [self.stem, self.stage1, self.stage2, self.stage3, self.stage4]

    def load_pretrained(self, path):
        """Load the architecture's pretrained weights from `path` (strict)."""
        sd = torch.load(path, map_location='cpu', weights_only=False)
        sd = sd.get('state_dict', sd)
        bb = {k[len('backbone.'):]: v for k, v in sd.items() if k.startswith('backbone.')}
        self.load_state_dict(bb, strict=True)

    def forward(self, x):
        """Run the module."""
        B, C, T, H, W = x.shape
        self._freeze_bn_stats()
        h = x.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
        for unit in self.blocks:
            h = self._run(unit, h)
        return self.tokens(h, B, T)


# --------------------------------------------------------------------------- original V-JEPA 2

def build_vjepa2_orig(version='large', pretrained=True, weights=''):
    """tracktail's V-JEPA ViT configured like the original V-JEPA 2 (256 px, no modality embeds)."""
    from tracktail.model import vjepa2 as vj
    builder = {'large': vj.vit_large, 'base': vj.vit_base}.get(version)
    if builder is None:
        raise ValueError(f'vjepa2-orig: video_encoder_version must be large or base, got {version!r}')
    enc = builder(patch_size=16, img_size=(256, 256), num_frames=64, tubelet_size=2, use_sdpa=True,
                  use_silu=False, wide_silu=True, uniform_power=False, use_rope=True,
                  interpolate_rope=True, modality_embedding=False)
    if pretrained:
        raw = torch.load(resolve_weights('vjepa2-orig', weights), map_location='cpu', mmap=True,
                         weights_only=False)['encoder']
        raw = vj._clean_backbone_key(raw)
        last = len(enc.norms_block) - 1   # V-JEPA 2's final `norm` is the last-layer output norm
        for k in ('weight', 'bias'):
            raw[f'norms_block.{last}.{k}'] = raw.pop(f'norm.{k}')
        res = enc.load_state_dict(raw, strict=False)
        extra = [k for k in res.missing_keys if not k.startswith('norms_block.')]
        if extra or res.unexpected_keys:
            raise RuntimeError(f'V-JEPA 2 checkpoint mismatch: missing {extra}, '
                               f'unexpected {res.unexpected_keys}')
    return enc


# --------------------------------------------------------------------------- factory + injection

def build_scene_encoder(arch, version='large', pretrained=True, weights=''):
    """The encoder for `arch` (never `vjepa2`). `pretrained` falsy => random init, nothing loaded."""
    if arch == 'vjepa2-orig':
        return build_vjepa2_orig(version, pretrained, weights)
    if arch in ('dinov3-image', 'dinov3-video'):
        if version not in DINO_SPECS:
            raise ValueError(f'{arch}: video_encoder_version must be one of {sorted(DINO_SPECS)}, '
                             f'got {version!r}')
        enc = DinoV3Encoder(video=arch == 'dinov3-video', **DINO_SPECS[version])
    elif arch == 'resnet50':
        enc = ResNet50Encoder()
    elif arch == 'cspnext-m':
        enc = CSPNeXtEncoder()
    else:
        raise ValueError(f'unknown video_encoder_arch {arch!r}; choose one of {ARCHS}')
    if pretrained:
        enc.load_pretrained(resolve_weights(arch, weights))
    return enc


@contextlib.contextmanager
def scene_encoder_for(arch, version='large', weights=''):
    """Make `SceneRepresentation` build `arch` instead of V-JEPA while the block is open."""
    if arch == 'vjepa2':
        yield
        return
    from tracktail.model import encoder_decoder as ed
    name = {'base': 'vjepa2_1_vit_base_384', 'large': 'vjepa2_1_vit_large_384',
            'giant': 'vjepa2_1_vit_giant_384', 'gigantic': 'vjepa2_1_vit_gigantic_384'}[version]
    original = getattr(ed, name)

    def factory(pretrained=True):
        """Stand-in for the V-JEPA factory returning (adapter, None)."""
        return build_scene_encoder(arch, version, pretrained, weights), None

    setattr(ed, name, factory)
    try:
        yield
    finally:
        setattr(ed, name, original)
