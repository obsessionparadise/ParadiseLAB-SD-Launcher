"""Core math + patching machinery for the Krea2 text-fusion enhancer.

Krea2 conditions the DiT on a (B, L, 12, 2560) stack of Qwen3-VL hidden-state
"taps".  A small text-fusion stage (layerwise blocks -> projector -> refiners)
turns that into (B, L, hidden) tokens.  The enhancer runs the fusion twice:

  reference : on the untouched taps
  candidate : on taps whose 24 half-width chunks (12 taps x 2 halves) are
              multiplied by a per-chunk gain profile and a global multiplier

and returns  reference + clamp(candidate - reference), where the clamp bounds
the per-token relative change (||delta|| / ||reference||) to `rel_cap`.
`strength` interpolates gains/global multiplier between neutral (0.0) and the
full profile (1.0), and extrapolates up to 2.0.

`text_scale` is independent: it multiplies the output of the external `txtmlp`
(fused text tokens right before they join the shared DiT stream).

Detail guard: both effects are multiplied by a late-step taper envelope
(see `taper_factor`).  Prompt adherence / composition is decided early; fine
anatomy (fingers, nails, toes) is resolved in the last steps, where over-scaled
text tokens over-condition the image tokens and push details off-manifold.
"""
from __future__ import annotations

import math
import os
import re
from collections import OrderedDict
from typing import Any, Callable, Optional, Sequence

import torch

# --------------------------------------------------------------------------- #
# Krea2 layout constants
# --------------------------------------------------------------------------- #
KREA2_TAP_LAYERS = (2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35)
KREA2_TAP_COUNT = len(KREA2_TAP_LAYERS)  # 12
KREA2_TAP_DIM = 2560
KREA2_CHUNKS_PER_TAP = 2
KREA2_CHUNK_COUNT = KREA2_TAP_COUNT * KREA2_CHUNKS_PER_TAP  # 24
KREA2_CHUNK_DIM = KREA2_TAP_DIM // KREA2_CHUNKS_PER_TAP  # 1280

# Gain profile at full strength (12 values; see chunk_gains for how they map
# onto the 24 flat chunks).  Entries 7, 8, 10 are boosted, the rest neutral.
DEFAULT_PROFILE_12 =(1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.5, 5.0, 1.1, 4.0, 1.0)
DEFAULT_GLOBAL_MULTIPLIER = 15.0
DEFAULT_TOKEN_REL_CAP = 0.75

STRENGTH_RANGE = (0.0, 2.0)
TEXT_SCALE_RANGE = (0.25, 4.0)

# Late-step taper (detail guard).  The enhancer / text_scale effect is held at
# full value until `taper_start`, fades out with a cosine ramp, and reaches
# `late_floor` (fraction of the effect that remains) at `taper_end`.
# late_floor=1.0 disables the taper (legacy behaviour).
# Heuristic defaults (NOT tuned on Krea2): inspired by the guidance-interval idea (Kynkaanniemi et al. 2024),
# which is about CFG, not about this node's mechanism.
DEFAULT_TAPER_START = 0.45
DEFAULT_TAPER_END = 0.85
DEFAULT_LATE_FLOOR = 0.0
# The two nodes whose IDs exist in the original pack (ComfyUI-Krea2T-Enhancer, Krea2T-Enhancer-Advanced) default to the ORIGINAL
# behaviour (no fade), so a workflow saved with the original pack renders the same here.  Every other node keeps DEFAULT_LATE_FLOOR.
LEGACY_LATE_FLOOR = 1.0
# Early fade-in: the effect ramps up from `early_floor` to full by `fade_in_end`, so the
# first (layout-forming) steps are not over-pushed.  early_floor=1.0 disables it.
DEFAULT_EARLY_FLOOR = 1.0
DEFAULT_FADE_IN_END = 0.0
# Depth release ("text re-anchoring release"): text_scale enlarges the text residual stream,
# which -- because every block RMS-normalises its input -- mostly makes the text tokens update
# less per block (they stay close to their raw embedding instead of co-evolving with the image).
# The release shrinks the text stream back to its natural size over a window of blocks, so the
# late (fine-detail) blocks see normally-adapted text.  release_start=1.0 disables it.
DEFAULT_RELEASE_START = 1.0
DEFAULT_RELEASE_SPAN = 0.3
# Trust region (optional, costs one extra forward pass on active steps): no location's
# correction may exceed delta_cap x the natural prediction's magnitude.  0 = off.
DEFAULT_DELTA_CAP = 0.0
# Concept steer: shift every text token's taps toward (positive concept - negative concept) by
# steer_strength x STEER_BASE of the token's own per-tap magnitude.  0 = off.
DEFAULT_STEER_STRENGTH = 0.0
STEER_BASE = 0.10                 # heuristic, not tuned
MIN_STEER_SEPARATION = 0.01       # relative |mean_pos - mean_neg| / |mean| below which steering is refused
# Skip-layer guidance (SLG / PAG family): an extra pass with a few blocks skipped; the output is pushed
# away from that degraded prediction (v + scale*(v - v_skipped)), which sharpens structure/anatomy.
# ComfyUI's built-in SkipLayerGuidanceDiT cannot do this on Krea2 (its model has no block-replace hook).
DEFAULT_SKIP_SCALE = 0.0
DEFAULT_SKIP_LAYERS = "8, 9, 10"      # 28 blocks; SD3.5's "7, 8, 9" of 24 sits at the same relative depth
DEFAULT_SKIP_START = 0.0
DEFAULT_SKIP_END = 0.30
# Detail-pass guard: multiplier on the whole enhancer effect (strength, text_scale, steer) for PARTIAL-denoise
# passes (refine / detailer / img2img).  The text push is for composing the scene; re-applying it on an already
# composed, enlarged canvas can re-assert prompt objects everywhere (repeated "background" elements).
DEFAULT_PARTIAL_SCALE = 1.0
# RoPE position fit: when the image-token grid is larger than the grid the model was trained on, positions
# beyond that range are out-of-distribution (a known cause of repeated/duplicated content).  0 = off.
DEFAULT_ROPE_GRID = 0


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def bounded_float(value, default: float, lo: float, hi: float) -> float:
    try:
        v = float(value)
    except Exception:
        v = default
    if not math.isfinite(v):
        v = default
    return max(lo, min(hi, v))


def is_krea2_dm(dm: Any) -> bool:
    """True if `dm` exposes the Krea2 text-fusion layout we know how to patch."""
    try:
        return (
            hasattr(dm, "txtfusion")
            and hasattr(dm, "txtmlp")
            and hasattr(dm, "blocks")
            and hasattr(dm.txtfusion, "layerwise_blocks")
            and hasattr(dm.txtfusion, "projector")
            and hasattr(dm.txtfusion, "refiner_blocks")
            and int(getattr(dm, "txtlayers", 0)) == KREA2_TAP_COUNT
            and int(getattr(dm, "txtdim", 0)) == KREA2_TAP_DIM
        )
    except Exception:
        return False


def parse_profile(text: str, default: Sequence[float] = DEFAULT_PROFILE_12) -> tuple[float, ...]:
    """Parse 'a,b,c,...' (12 floats) into a tap profile; blank -> default."""
    text = (text or "").strip()
    if not text:
        return tuple(float(v) for v in default)
    parts = [p for p in text.replace(";", ",").replace("\n", ",").split(",") if p.strip()]
    if len(parts) != KREA2_TAP_COUNT:
        raise ValueError(
            f"tap_profile needs exactly {KREA2_TAP_COUNT} comma-separated numbers "
            f"(one per Qwen tap, layers {KREA2_TAP_LAYERS}); got {len(parts)}."
        )
    vals = []
    for p in parts:
        try:
            v = float(p)
        except ValueError:
            raise ValueError(f"tap_profile entry {p.strip()!r} is not a number") from None
        if not math.isfinite(v):
            raise ValueError(f"tap_profile entry {p.strip()!r} is not finite")
        vals.append(max(0.0, min(50.0, v)))
    return tuple(vals)


def build_sigma_table(model, points: int = 257):
    """Sample the model's own schedule: progress -> sigma, via ComfyUI's `percent_to_sigma`.

    `percent_to_sigma(p)` is the official, class-independent API (ModelSamplingFlux -- which Krea2 uses --
    ModelSamplingDiscreteFlow, ...).  Returns (times, sigmas) as ascending python lists
    (time t = 1 - progress), or None if unavailable/implausible.  Used to find where a
    partial-denoise pass (refine / detailer) starts on the full schedule.
    """
    try:
        ms = model.get_model_object("model_sampling")
        ts, ss = [], []
        for i in range(points):                   # progress 1 -> 0  =>  time 0 -> 1, sigma ascending
            p = 1.0 - i / (points - 1)
            sg = ms.percent_to_sigma(p)
            ts.append(1.0 - p)
            ss.append(float(sg.item() if torch.is_tensor(sg) else sg))
        if not all(math.isfinite(v) for v in ss):
            return None
        if any(b < a - 1e-9 for a, b in zip(ss, ss[1:])):
            return None
        if not (abs(ss[0]) < 1e-3 and abs(ss[-1] - 1.0) < 1e-3):    # must span sigma 0 .. 1
            return None
        return ts, ss
    except Exception:
        return None


def sigma_to_abs_progress(sigma: float, table=None) -> float:
    """Absolute position of `sigma` on the full 1 -> 0 schedule, as progress in [0, 1]."""
    sigma = max(0.0, min(1.0, float(sigma)))
    if table is None:
        return 1.0 - sigma
    ts, ss = table
    lo, hi = 0, len(ss) - 1
    if sigma <= ss[lo]:
        return 1.0 - ts[lo]
    if sigma >= ss[hi]:
        return 1.0 - ts[hi]
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if ss[mid] <= sigma:
            lo = mid
        else:
            hi = mid
    span = max(ss[hi] - ss[lo], 1e-12)
    t = ts[lo] + (ts[hi] - ts[lo]) * (sigma - ss[lo]) / span
    return 1.0 - t


def step_progress(transformer_options: dict, sigma_table=None) -> tuple[Optional[float], float]:
    """(progress in [0,1] or None if unknown, current sigma).

    progress is the ABSOLUTE position on the full noise schedule:
      * full pass (starts at sigma ~1): index of the current step / (N-1)
      * partial pass (refine / detailer / img2img, starts at sigma < 1): continues from
        where that sigma sits on the full schedule, so a denoise=0.4 refine pass starts
        at ~0.6, not at 0.  Detail passes therefore get the late-stage (faded) treatment.
    If only the current sigma is known, falls back to its absolute position.  With
    neither, progress is None (effect stays active).
    """
    sigma = transformer_options.get("sigmas")
    sigma_value = 0.0
    have_sigma = False
    if torch.is_tensor(sigma) and sigma.numel() > 0:
        sigma_value = float(sigma.detach().flatten()[0].float().item())
        have_sigma = True
    elif isinstance(sigma, (int, float)):
        sigma_value = float(sigma)
        have_sigma = True

    sample_sigmas = transformer_options.get("sample_sigmas")
    if torch.is_tensor(sample_sigmas) and sample_sigmas.numel() > 1:
        sig = sample_sigmas.detach().float().flatten()
        idx = int(torch.argmin((sig - sigma_value).abs()).item())
        within = idx / max(1, int(sig.numel()) - 1)
        start_sigma = float(sig[0].item())
        p0 = 0.0
        if math.isfinite(start_sigma) and start_sigma < 0.995:
            p0 = sigma_to_abs_progress(start_sigma, sigma_table)
        return p0 + (1.0 - p0) * within, sigma_value
    if have_sigma and math.isfinite(sigma_value):
        return sigma_to_abs_progress(sigma_value, sigma_table), sigma_value
    return None, sigma_value


def taper_factor(progress: Optional[float], start: float, end: float, floor: float) -> float:
    """Multiplier in [floor, 1] applied to the enhancement at `progress`.

    1.0 up to `start`, cosine ramp down to `floor` at `end`, `floor` afterwards.
    Unknown progress -> 1.0 (no taper).
    """
    floor = max(0.0, min(1.0, float(floor)))
    if progress is None or floor >= 1.0:
        return 1.0
    start, end = float(start), float(end)
    if end < start:
        start, end = end, start
    if progress <= start:
        return 1.0
    if progress >= end or end <= start:
        return floor
    t = (progress - start) / (end - start)
    smooth = 0.5 * (1.0 + math.cos(math.pi * t))  # 1 -> 0
    return floor + (1.0 - floor) * smooth


def fade_in_factor(progress: Optional[float], end: float, floor: float) -> float:
    """Multiplier in [floor, 1]: ramps floor -> 1 (cosine) over progress 0 -> `end`."""
    floor = max(0.0, min(1.0, float(floor)))
    end = float(end)
    if progress is None or floor >= 1.0 or end <= 0.0 or progress >= end:
        return 1.0
    if progress <= 0.0:
        return floor
    smooth = 0.5 * (1.0 - math.cos(math.pi * progress / end))  # 0 -> 1
    return floor + (1.0 - floor) * smooth


def release_plan(num_blocks: int, start: float, span: float) -> Optional[tuple[int, int]]:
    """(first_block, block_count) of the release window, or None when disabled."""
    start = float(start)
    if num_blocks <= 0 or start >= 1.0:
        return None
    first = max(0, min(num_blocks - 1, int(round(max(0.0, start) * num_blocks))))
    count = max(1, int(round(max(0.0, float(span)) * num_blocks)))
    count = min(count, num_blocks - first)
    return first, count


def make_release_forward(orig_forward: Callable, ratio: float) -> Callable:
    """Wrap a SingleStreamBlock.forward: scale the TEXT part of the stream by `ratio` first.

    Text tokens are the first `img_slice[0]` rows of the joint sequence.  The input tensor is never
    modified in place (a new tensor is built), so nothing else holding a reference to it can be affected.
    """
    def forward(x, *args, **kwargs):
        opts = kwargs.get("transformer_options")
        if opts is None:
            opts = next((a for a in args if isinstance(a, dict)), None)
        sl = opts.get("img_slice") if isinstance(opts, dict) else None
        if sl and torch.is_tensor(x) and x.ndim == 3:
            n = int(sl[0])
            if 0 < n < x.shape[1]:
                x = torch.cat((x[:, :n] * ratio, x[:, n:]), dim=1)
        return orig_forward(x, *args, **kwargs)
    return forward


def trust_region(anchor: torch.Tensor, boosted: torch.Tensor, cap: float, p: float = 4.0, want_stats: bool = True):
    """anchor + soft-capped (boosted - anchor).

    Per spatial location (norm over the channel dim 1) the correction is limited to about
    `cap` x the natural prediction's norm, with a smooth p-norm soft clip:
        |d'| = |d| / (1 + (|d|/L)^p)^(1/p)  <  L,   L = cap * max(|anchor|, 0.1 * mean|anchor|)
    Small corrections pass through almost unchanged.  Non-finite `boosted` -> `anchor`.
    Returns (output, stats dict).
    """
    a = anchor.float()
    b = boosted.float()
    if not bool(torch.isfinite(b).all()):
        return anchor, {"fallback": True}
    d = b - a
    dn = d.norm(dim=1, keepdim=True)
    an = a.norm(dim=1, keepdim=True)
    floor = 0.1 * an.mean(dim=tuple(range(2, an.ndim)), keepdim=True)
    limit = float(cap) * torch.maximum(an, floor).clamp_min(1e-8)
    ratio = dn / limit
    scale = (1.0 + ratio.pow(p)).pow(-1.0 / p)
    out = (a + d * scale).to(anchor.dtype)
    if not want_stats:
        return out, {"fallback": False}
    rel = dn / an.clamp_min(1e-8)
    stats = {
        "fallback": False,
        "rel_mean": float(rel.mean()), "rel_p95": float(torch.quantile(rel.flatten()[:1_000_000].float(), 0.95)),
        "kept_mean": float(scale.mean()),
    }
    return out, stats


def _cond_taps(cond) -> torch.Tensor:
    """CONDITIONING (output of a Krea2 CLIPTextEncode) -> (L, 12, 2560) float32."""
    t = cond[0][0] if isinstance(cond, (list, tuple)) and len(cond) and isinstance(cond[0], (list, tuple)) else None
    if not torch.is_tensor(t) or t.ndim != 3 or t.shape[-1] != KREA2_TAP_COUNT * KREA2_TAP_DIM:
        raise ValueError("steer conditioning is not a Krea2 text encoding (expected last dim 12*2560)")
    return t[0].detach().float().reshape(t.shape[1], KREA2_TAP_COUNT, KREA2_TAP_DIM)


def concept_direction(cond_positive, cond_negative) -> torch.Tensor:
    """Mean-difference concept vector (12, 2560), normalised to unit RMS.

    Activation-steering style: mean over tokens (skipping token 0, the usual attention sink,
    when there is more than one) of the positive encoding minus the same for the negative one.
    Prompts may differ in length.
    """
    def pooled(c):
        e = _cond_taps(c)
        return (e[1:] if e.shape[0] > 1 else e).mean(dim=0)
    mp, mn = pooled(cond_positive), pooled(cond_negative)
    d = mp - mn
    rms = d.pow(2).mean().sqrt()
    if not bool(torch.isfinite(rms)) or float(rms) < 1e-8:
        raise ValueError("steer concepts are identical - nothing to steer")
    ref = 0.5 * (mp.pow(2).mean().sqrt() + mn.pow(2).mean().sqrt())
    rel = float(rms / ref.clamp_min(1e-8))
    if rel < MIN_STEER_SEPARATION:
        raise ValueError(f"steer concepts are too similar (relative difference {rel:.4f} < {MIN_STEER_SEPARATION}); "
                         "normalising such a tiny difference would only amplify noise")
    return d / rms


def apply_steer(x: torch.Tensor, vec: torch.Tensor, amount: float) -> torch.Tensor:
    """x: (B, L, 12, D) taps.  Adds amount*STEER_BASE * vec * (token's own per-tap RMS)."""
    if amount <= 0.0:
        return x
    xf = x.float()
    rms = xf.pow(2).mean(dim=-1, keepdim=True).sqrt()
    out = xf + (float(amount) * STEER_BASE) * vec.to(device=x.device, dtype=torch.float32) * rms
    return torch.where(torch.isfinite(out), out, xf).to(x.dtype)


def steer_config(tag: str, steer_strength, steer_positive, steer_negative) -> dict:
    """Config entries for the node apply(); never raises (a bad steer input just disables steering)."""
    strength = bounded_float(steer_strength, DEFAULT_STEER_STRENGTH, 0.0, 3.0)
    vec = None
    if (steer_positive is None) != (steer_negative is None):
        print(f"[{tag}] steer: connect BOTH steer_positive and steer_negative; steering is off.")
    elif steer_positive is not None and strength > 0.0:
        try:
            vec = concept_direction(steer_positive, steer_negative)
        except Exception as e:
            print(f"[{tag}] steer disabled: {e}")
    return {"steer_strength": strength, "_steer_vec": vec}


def style_config(tag: str, style_strength, style_positive, style_negative) -> dict:
    """Second, independent concept steer (e.g. lighting / photographic style).  Never raises."""
    c = steer_config(tag + "/style", style_strength, style_positive, style_negative)
    return {"style_strength": c["steer_strength"], "_style_vec": c["_steer_vec"]}


def style_inputs() -> dict:
    """Optional inputs for the style steer (appended last)."""
    return {
        "style_strength": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 3.0, "step": 0.05,
                                     "tooltip": "Second concept steer, independent of steer_*: e.g. natural candid daylight (positive) vs polished cinematic look (negative). "
                                                "0 = off. Follows the same step fade; global lighting is decided early, so early strength matters most."}),
        "style_positive": ("CONDITIONING", {"tooltip": "Encode the look you WANT (e.g. an unedited snapshot in flat natural midday light)."}),
        "style_negative": ("CONDITIONING", {"tooltip": "Encode the look you want to AVOID (e.g. cinematic golden-hour glow, glossy retouched HDR)."}),
    }


def steer_inputs() -> dict:
    """Optional inputs: concept steering by two encoded prompts (appended last)."""
    return {
        "steer_strength": ("FLOAT", {"default": DEFAULT_STEER_STRENGTH, "min": 0.0, "max": 3.0, "step": 0.05,
                                     "tooltip": "Concept steer: 1.0 shifts each text token's taps by 10% of their own size toward "
                                                "(steer_positive - steer_negative). 0 = off. Follows the same step fade as the boost."}),
        "steer_positive": ("CONDITIONING", {"tooltip": "Encode the concept you WANT (e.g. a tall, slender, commanding woman)."}),
        "steer_negative": ("CONDITIONING", {"tooltip": "Encode the opposite concept (e.g. a short, chubby, timid woman)."}),
    }


def parse_layers(text, num_blocks: int) -> list[int]:
    """'8, 9, 10' -> [8, 9, 10] (unique, in range)."""
    out = []
    for tok in re.findall(r"\d+", str(text or "")):
        i = int(tok)
        if 0 <= i < num_blocks and i not in out:
            out.append(i)
    return out


def skip_inputs() -> dict:
    """Optional widgets for skip-layer guidance (appended last)."""
    return {
        "skip_scale": ("FLOAT", {"default": DEFAULT_SKIP_SCALE, "min": 0.0, "max": 10.0, "step": 0.1,
                                 "tooltip": "Skip-layer guidance strength: v + scale*(v - v_with_layers_skipped). 0 = off. "
                                            "Costs one extra forward pass on the steps inside the window. Try 1-3."}),
        "skip_layers": ("STRING", {"default": DEFAULT_SKIP_LAYERS, "multiline": False,
                                   "tooltip": "Comma-separated block indices to skip (Krea2 has 28, index 0-27). 2-3 layers work best "
                                              "(Concept Guidance, arXiv 2608.14172). The best layers are model/concept specific: sweep them."}),
        "skip_start": ("FLOAT", {"default": DEFAULT_SKIP_START, "min": 0.0, "max": 1.0, "step": 0.01,
                                 "tooltip": "Skip guidance active from this fraction of the run..."}),
        "skip_end": ("FLOAT", {"default": DEFAULT_SKIP_END, "min": 0.0, "max": 1.0, "step": 0.01,
                               "tooltip": "...until this fraction. Structure forms early, so keep it in the first third."}),
    }


def skip_config(skip_scale, skip_layers, skip_start, skip_end) -> dict:
    a, b = sorted((bounded_float(skip_start, DEFAULT_SKIP_START, 0.0, 1.0), bounded_float(skip_end, DEFAULT_SKIP_END, 0.0, 1.0)))
    return {"skip_scale": bounded_float(skip_scale, DEFAULT_SKIP_SCALE, 0.0, 10.0),
            "skip_layers": str(skip_layers or ""), "skip_start": a, "skip_end": b}


def pass_start_progress(transformer_options: dict, sigma_table=None) -> float:
    """Absolute schedule position where the CURRENT sampler pass starts (0 for a full pass)."""
    ss = transformer_options.get("sample_sigmas")
    if torch.is_tensor(ss) and ss.numel() > 1:
        first = float(ss.detach().flatten()[0].float().item())
        if math.isfinite(first) and first < 0.995:
            return sigma_to_abs_progress(first, sigma_table)
    return 0.0


def make_rope_fit(train_grid: int) -> Callable:
    """`post_input` patch for Krea2: compress image-token positions so the grid never exceeds `train_grid` tokens per side.

    Position interpolation (as for long-context LLMs): ids on the h/w axes are multiplied by
    train_grid / max(h, w) when the grid is larger.  Text ids and grids that already fit are untouched.
    """
    def fit(args: dict) -> dict:
        ids = args.get("img_ids")
        if torch.is_tensor(ids) and ids.numel():
            extent = float(max(ids[..., 1].max(), ids[..., 2].max())) + 1.0
            if extent > train_grid:
                f = float(train_grid) / extent
                ids = ids.clone()
                if not ids.is_floating_point():
                    ids = ids.float()                       # integer ids would truncate the fractional positions
                ids[..., 1:] = ids[..., 1:] * f
                args = {**args, "img_ids": ids}
        return args
    return fit


class _RopeFitExecutor:
    """Proxy for the wrapper executor: injects the position-fit patch for each call and removes it afterwards."""

    def __init__(self, inner, train_grid: int):
        self._inner, self._fit = inner, make_rope_fit(train_grid)

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def __call__(self, *a, **k):
        o = k.get("transformer_options")
        if o is None:
            o = next((x for x in a if isinstance(x, dict)), None)
        if not isinstance(o, dict):
            return self._inner(*a, **k)
        missing = object()
        prev = o.get("patches", missing)
        patches = dict(prev) if prev is not missing else {}
        patches["post_input"] = list(patches.get("post_input", [])) + [self._fit]
        o["patches"] = patches
        try:
            return self._inner(*a, **k)
        finally:
            if prev is missing:
                o.pop("patches", None)
            else:
                o["patches"] = prev


def scope_inputs() -> dict:
    """Optional widgets: where the enhancer applies (appended last)."""
    return {
        "partial_pass_scale": ("FLOAT", {"default": DEFAULT_PARTIAL_SCALE, "min": 0.0, "max": 1.0, "step": 0.05,
                                         "tooltip": "Multiplier on the whole enhancer effect in PARTIAL-denoise passes (refine, detailer, img2img). "
                                                    "0 = the enhancer is off there (they see the plain model). 1 = no change. Base pass is never affected. "
                                                    "Try 0 if the refine pass adds repeated background elements."}),
        "rope_train_grid": ("INT", {"default": DEFAULT_ROPE_GRID, "min": 0, "max": 512, "step": 1,
                                    "tooltip": "EXPERIMENTAL position fit: if the image grid (pixels/16 per side) exceeds this, positions are compressed to fit. "
                                               "0 = off. 128 = the 2048 px limit. Targets duplicated content on oversized canvases; may soften fine detail."}),
    }


def scope_config(partial_pass_scale, rope_train_grid) -> dict:
    return {"partial_pass_scale": bounded_float(partial_pass_scale, DEFAULT_PARTIAL_SCALE, 0.0, 1.0),
            "rope_train_grid": max(0, min(512, int(rope_train_grid or 0)))}


# --------------------------------------------------------------------------- #
# Natural-light grade (image space)
# --------------------------------------------------------------------------- #

def _gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur of (B, C, H, W); large sigmas are computed on a downscaled copy (accurate for low frequencies)."""
    if sigma <= 0.3:
        return x
    f = int(max(1, min(16, sigma // 4)))
    src = x
    if f > 1:
        src = torch.nn.functional.avg_pool2d(x, f, ceil_mode=True)
        sigma = sigma / f
    r = max(1, int(math.ceil(3.0 * sigma)))
    k = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-(k * k) / (2.0 * sigma * sigma)); k = k / k.sum()
    c = src.shape[1]
    pad = (r, r, r, r)
    y = torch.nn.functional.pad(src, pad, mode="replicate")
    y = torch.nn.functional.conv2d(y, k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    y = torch.nn.functional.conv2d(y, k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)
    if f > 1:
        y = torch.nn.functional.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)
    return y


def _guided_base(lum: torch.Tensor, radius_frac: float = 0.02, eps: float = 0.01) -> torch.Tensor:
    """Edge-preserving smooth 'base layer' of a (B,1,H,W) luminance map: a fast guided filter (He et al.) with the image
    as its own guide.  Unlike a plain Gaussian it does not bleed brightness across strong edges (no halos)."""
    H, W = lum.shape[-2:]
    f = max(1, int(max(H, W) // 640))
    I = torch.nn.functional.avg_pool2d(lum, f, ceil_mode=True) if f > 1 else lum
    r = max(1, int(round(radius_frac * max(H, W) / f)))
    def box(x):
        return torch.nn.functional.avg_pool2d(torch.nn.functional.pad(x, (r, r, r, r), mode="replicate"), 2 * r + 1, stride=1)
    mean_i = box(I)
    var = (box(I * I) - mean_i * mean_i).clamp_min(0)
    a = var / (var + eps)
    b = mean_i - a * mean_i
    a, b = box(a), box(b)
    if f > 1:
        a = torch.nn.functional.interpolate(a, size=(H, W), mode="bilinear", align_corners=False)
        b = torch.nn.functional.interpolate(b, size=(H, W), mode="bilinear", align_corners=False)
    return a * lum + b


NATURAL_LIGHT_DEFAULTS = {          # calibrated on ONE reference pair (see README); tune to taste
    "black_lift": 0.02, "highlight_gain": 0.20, "flatten_light": 0.35,
    "desaturate": 0.12, "neutralize_warmth": 0.0, "micro_contrast": 0.7,
}


ADAPT_LO, ADAPT_HI = 0.12, 0.40      # median luminance below LO -> grade off, above HI -> full (smoothstep in between)


def natural_light_grade(img: torch.Tensor, strength: float = 1.0, black_lift: float = 0.02, highlight_gain: float = 0.20,
                        flatten_light: float = 0.35, desaturate: float = 0.12, neutralize_warmth: float = 0.0,
                        micro_contrast: float = 0.7, preserve_exposure: bool = True,
                        adapt_to_scene: bool = False, micro_radius: float = 2.0) -> torch.Tensor:
    """Hazy, flat-lit, sun-bleached 'candid photo' tone: lifted blacks, bright highlights, less mid-scale contrast,
    less saturation, slightly less warmth, more fine texture.  img: (B, H, W, C>=3) float in [0, 1]; extra channels untouched.
    strength 0 returns the input unchanged; 1 applies the full grade; output is clamped to [0, 1].
    adapt_to_scene: scale the effect per image by its median brightness (smoothstep ADAPT_LO..ADAPT_HI), so night / dim
    scenes are left alone (filling their shadows would just make them grey) and bright daylight gets the full grade."""
    if not torch.is_tensor(img) or img.ndim != 4 or img.numel() == 0:
        return img                                                              # nothing sensible to grade
    try:
        strength = float(strength)
    except (TypeError, ValueError):
        return img
    if not math.isfinite(strength):
        return img                                                              # NaN/inf strength: leave the image alone
    s = max(0.0, min(1.0, strength))
    if s == 0.0:
        return img
    micro_radius = bounded_float(micro_radius, 2.0, 0.3, 32.0)         # blur sigma in PIXELS of the image being graded
    ch = img.shape[-1]
    if ch == 1:                                                                  # grayscale IMAGE: grade as RGB, average back
        rgb = natural_light_grade(img.expand(-1, -1, -1, 3), s, black_lift, highlight_gain, flatten_light, desaturate,
                                  neutralize_warmth, micro_contrast, preserve_exposure, adapt_to_scene,
                                  micro_radius=micro_radius)
        return rgb.mean(dim=-1, keepdim=True).to(img.dtype)
    if ch < 3:
        return img                                                              # 2 channels: undefined, leave untouched
    # NaN -> 0, +inf -> 1, -inf -> 0 so one bad pixel can never poison a whole image
    x = torch.nan_to_num(img[..., :3].float(), nan=0.0, posinf=1.0, neginf=0.0).permute(0, 3, 1, 2).clamp(0, 1)  # (B, 3, H, W)
    w = torch.tensor([0.2126, 0.7152, 0.0722], device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    lum = (x * w).sum(1, keepdim=True)
    if adapt_to_scene:
        med0 = lum.flatten(1).median(dim=1).values.view(-1, 1, 1, 1)
        tt = ((med0 - ADAPT_LO) / (ADAPT_HI - ADAPT_LO)).clamp(0.0, 1.0)
        s = s * tt * tt * (3.0 - 2.0 * tt)                 # per-image strength, shape (B,1,1,1)
    side = float(max(x.shape[-2:]))
    # 1) flat light = fill the shadows: lift the edge-preserving BASE layer where it is darker than average
    #    (no deep cast shadows), leave highlights alone, keep the detail layer -> no halos
    if flatten_light > 0:
        base = _guided_base(lum)
        mean_b = base.mean(dim=(2, 3), keepdim=True)
        lum2 = lum + s * flatten_light * (mean_b - base).clamp_min(0)
        x = (x * (lum2 / lum.clamp_min(1e-4)).clamp(0.5, 3.0)).clamp(0, 1)
        lum = (x * w).sum(1, keepdim=True)
    # 2) tone: lift blacks, then give the top end more gain (sun-bleached highlights)
    lift = s * black_lift
    g = s * highlight_gain
    t = lum * (1.0 - lift) + lift
    t = (t * (1.0 + g * t * t * t)).clamp(0, 1)         # cubic: bright end gains, midtones barely move
    if preserve_exposure:                               # keep each image's median brightness: a flatter look, not a brighter one
        med_in = lum.flatten(1).median(dim=1).values.clamp(0.02, 0.98).view(-1, 1, 1, 1)
        med_out = t.flatten(1).median(dim=1).values.clamp(0.02, 0.98).view(-1, 1, 1, 1)
        gamma = (torch.log(med_in) / torch.log(med_out)).clamp(0.8, 1.25)
        t = t.clamp_min(1e-4) ** (1.0 + s * (gamma - 1.0))
    x = x + (t - lum)                                  # shift luminance, keep chroma
    # 3) desaturate toward the new luminance
    lum3 = (x * w).sum(1, keepdim=True)
    x = lum3 + (x - lum3) * (1.0 - s * desaturate)
    # 4) slightly neutral white balance (less warm)
    if neutralize_warmth > 0:
        k = s * neutralize_warmth * 0.5
        x = torch.cat([x[:, 0:1] * (1.0 - k), x[:, 1:2], x[:, 2:3] * (1.0 + k)], dim=1)
    # 5) micro-contrast (small-radius unsharp on luminance) for photographic texture
    if micro_contrast > 0:
        lum4 = (x * w).sum(1, keepdim=True)
        x = x + s * micro_contrast * (lum4 - _gaussian_blur(lum4, micro_radius))
    out = x.clamp(0, 1).permute(0, 2, 3, 1)
    if img.shape[-1] > 3:
        out = torch.cat([out, img[..., 3:].float()], dim=-1)
    return out.to(img.dtype)


def guard_inputs() -> dict:
    """Optional widgets for the text_scale-based nodes (appended last)."""
    return {
        "release_start": ("FLOAT", {"default": DEFAULT_RELEASE_START, "min": 0.0, "max": 1.0, "step": 0.01,
                                    "tooltip": "EXPERIMENTAL depth release: fraction of depth where the enlarged text stream starts "
                                               "shrinking back to normal. 1.0 = off. 0.4 is a guess, not a tuned value. Has no effect while "
                                               "the Krea2 NAG node is active or the model is torch.compile'd."}),
        "release_span": ("FLOAT", {"default": DEFAULT_RELEASE_SPAN, "min": 0.02, "max": 1.0, "step": 0.01,
                                   "tooltip": "Fraction of depth over which the release happens (smooth)."}),
        "delta_cap": ("FLOAT", {"default": DEFAULT_DELTA_CAP, "min": 0.0, "max": 2.0, "step": 0.05,
                                "tooltip": "Trust region: max correction per location as a multiple of the natural prediction. "
                                           "0 = off. >0 costs one extra forward pass on steps where the boost is active. "
                                           "Try 0.3-0.5; turn on debug to read the measured ratios."}),
    }


def taper_inputs(late_floor_default: float = DEFAULT_LATE_FLOOR) -> dict:
    """Optional widgets shared by every node (appended last so old workflows still load)."""
    return {
        "late_floor": ("FLOAT", {"default": late_floor_default, "min": 0.0, "max": 1.0, "step": 0.05,
                                 "tooltip": "Fraction of the enhancement (strength AND text_scale) that is still "
                                            "applied in the final steps. 0 = fades out completely (hypothesis, unverified: "
                                            "protects fine detail such as fingers). 1 = no fade (the original pack's behaviour)."}),
        "taper_start": ("FLOAT", {"default": DEFAULT_TAPER_START, "min": 0.0, "max": 1.0, "step": 0.01,
                                  "tooltip": "Fraction of the run where the fade-out begins."}),
        "taper_end": ("FLOAT", {"default": DEFAULT_TAPER_END, "min": 0.0, "max": 1.0, "step": 0.01,
                                "tooltip": "Fraction of the run where the fade-out reaches late_floor."}),
        "early_floor": ("FLOAT", {"default": DEFAULT_EARLY_FLOOR, "min": 0.0, "max": 1.0, "step": 0.05,
                                  "tooltip": "Fraction of the effect applied on the FIRST step. 1 = no fade-in (legacy). "
                                             "Hypothesis only: if over-pushing the first steps distorts layout, try 0.0-0.3. Untested on Krea2."}),
        "fade_in_end": ("FLOAT", {"default": DEFAULT_FADE_IN_END, "min": 0.0, "max": 1.0, "step": 0.01,
                                  "tooltip": "Fraction of the run where the fade-in reaches full effect (0 = off)."}),
    }


def _rms(x: torch.Tensor) -> float:
    xf = x.detach().float()
    return float(torch.sqrt(torch.mean(xf * xf)).item())


_STATE = {"warned_fusion": False, "rerun_warnings": 0, "compile_noted": False}


def _is_compiled(module) -> bool:
    """True for torch.compile'd modules (TorchCompileModel node): instance-level forward patches don't apply to them."""
    return type(module).__name__ == "OptimizedModule" or hasattr(module, "_orig_mod")


def _limit_gain_for_dtype(x: torch.Tensor, gains: torch.Tensor, gmul: float) -> float:
    """Keep the scaled candidate input inside a safe fraction of the dtype range.

    Only matters for float16 (max 65504): Qwen taps contain large outlier channels and a
    big gain would overflow to inf -> NaN -> black image.  bf16/fp32 are untouched (no sync).
    """
    if x.dtype != torch.float16:
        return gmul
    try:
        peak = float(x.detach().abs().amax().float().item())
        total = float(gains.detach().float().max().item()) * gmul
        allowed = 0.25 * float(torch.finfo(x.dtype).max) / max(peak, 1e-6)
        if total > allowed and total > 0:
            return gmul * (max(allowed, 1.0) / total)
    except Exception:
        pass
    return gmul


def _non_finite(result) -> bool:
    if torch.is_tensor(result):
        return not bool(torch.isfinite(result).all())
    if isinstance(result, (tuple, list)):
        return any(_non_finite(r) for r in result)
    return False


# --------------------------------------------------------------------------- #
# text-fusion pieces
# --------------------------------------------------------------------------- #
def run_txtfusion(txtfusion, x, mask=None, transformer_options=None):
    """Re-run Krea2's text fusion from its parts.  Returns (out, projected)."""
    opts = transformer_options or {}
    b, seq, taps, dim = x.shape
    y = x.reshape(b * seq, taps, dim)
    for block in txtfusion.layerwise_blocks:
        y = block(y.contiguous(), mask=None, transformer_options=opts)
    tap_mix = y.reshape(b, seq, taps, dim).permute(0, 1, 3, 2).contiguous()
    projected = txtfusion.projector(tap_mix).squeeze(-1)
    out = projected
    for block in txtfusion.refiner_blocks:
        out = block(out, mask=mask, transformer_options=opts)
    return out, projected


def chunk_gains(
    profile12: Sequence[float], strength: float, device, dtype, layout: str = "original"
) -> torch.Tensor:
    """Per-chunk gain vector (24,) after blending with `strength`.

    x is (B, L, 12, 2560); x.reshape(B, L, 24, 1280) makes chunk index
    c = tap*2 + half.  Layouts:

      "original": gain[c] = profile[c % 12]   (profile repeated twice over the 24
                  flat chunks -- this is what the reference node does, and what
                  the default numbers were tuned against, so it is the default)
      "per_tap" : gain[c] = profile[c // 2]   (each tap's two halves share one
                  gain -- the 'obvious' reading; experimental, not reference)
    """
    p = tuple(float(v) for v in profile12)
    if layout == "per_tap":
        flat = tuple(p[c // KREA2_CHUNKS_PER_TAP] for c in range(KREA2_CHUNK_COUNT))
    else:
        flat = p * KREA2_CHUNKS_PER_TAP
    base = torch.tensor(flat, device=device, dtype=torch.float32)
    return (1.0 + float(strength) * (base - 1.0)).to(dtype=dtype)


class FusionCache:
    """Tiny LRU for fusion results.

    Text fusion does not depend on the timestep, so for a fixed prompt the same
    reference/candidate pair is recomputed every step.  We key on the input
    tensor identity *and* a content fingerprint, so a recycled allocation can
    never produce a stale hit.
    """

    def __init__(self, capacity: int = 4):
        self.capacity = capacity
        self._d: "OrderedDict[tuple, Any]" = OrderedDict()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _tensor_key(t: Optional[torch.Tensor]):
        if t is None:
            return None
        try:
            version = int(t._version)
        except Exception:
            version = -1
        return (t.data_ptr(), tuple(t.shape), str(t.dtype), str(t.device), version)

    @staticmethod
    def _weights_fingerprint(module, max_params: int = 6, sample: int = 64):
        """Cheap fingerprint of a module's current weights (first/last `sample` values of its first few tensors).
        ComfyUI patches LoRA weights into the SAME module object in place, so identity alone cannot detect a change."""
        try:
            total, seen = 0.0, 0
            for prm in module.parameters():
                flat = prm.detach().flatten()
                total += float(flat[:sample].float().sum()) + float(flat[-sample:].float().sum())
                seen += 1
                if seen >= max_params:
                    break
            return round(total, 6) if seen else None
        except Exception:
            return None

    def key(self, owner, x, mask, params: tuple):
        """Cache key, or None when the weights cannot be fingerprinted (then nothing is cached)."""
        wfp = self._weights_fingerprint(owner)
        if wfp is None:
            return None
        fp = float(x.detach().float().sum().item())
        return (id(owner), wfp, self._tensor_key(x), self._tensor_key(mask), fp, params)

    def get(self, key):
        if key in self._d:
            self._d.move_to_end(key)
            self.hits += 1
            return self._d[key]
        self.misses += 1
        return None

    def put(self, key, value):
        self._d[key] = value
        self._d.move_to_end(key)
        while len(self._d) > self.capacity:
            self._d.popitem(last=False)

    def clear(self):
        self._d.clear()


_GLOBAL_CACHE = FusionCache()


def enhanced_txtfusion(
    txtfusion,
    x: torch.Tensor,
    mask=None,
    transformer_options=None,
    *,
    strength: float,
    profile12: Sequence[float] = DEFAULT_PROFILE_12,
    global_multiplier: float = DEFAULT_GLOBAL_MULTIPLIER,
    rel_cap: float = DEFAULT_TOKEN_REL_CAP,
    layout: str = "original",
    collect_debug: bool = False,
    cache: Optional[FusionCache] = None,
):
    """Return (enhanced_out, debug_dict_or_None)."""
    opts = transformer_options or {}
    b, seq, taps, dim = x.shape

    ckey = None
    if cache is not None and not collect_debug:
        ckey = cache.key(
            txtfusion, x, mask,
            (round(strength, 6), tuple(profile12), round(global_multiplier, 6), round(rel_cap, 6), layout),
        )
        hit = cache.get(ckey) if ckey is not None else None
        if hit is not None:
            return hit, None

    ref_out, ref_proj = run_txtfusion(txtfusion, x, mask, opts)

    gains = chunk_gains(profile12, strength, x.device, x.dtype, layout)
    gmul = 1.0 + float(strength) * (float(global_multiplier) - 1.0)
    gmul = _limit_gain_for_dtype(x, gains, gmul)
    scaled_x = (
        x.reshape(b, seq, KREA2_CHUNK_COUNT, KREA2_CHUNK_DIM)
        * gains.view(1, 1, KREA2_CHUNK_COUNT, 1)
        * gmul
    ).reshape_as(x)
    cand_out, cand_proj = run_txtfusion(txtfusion, scaled_x, mask, opts)

    ref_f = ref_out.detach().float()
    cand_f = cand_out.detach().float()
    # Blackout guard: any token whose candidate came out inf/NaN falls back to the
    # untouched reference for that token (no host sync; pure tensor ops).
    cand_ok = torch.isfinite(cand_f).all(dim=-1, keepdim=True)
    delta = torch.where(cand_ok, cand_f - ref_f, torch.zeros_like(ref_f))
    base_rms = torch.sqrt(torch.mean(ref_f ** 2, dim=-1, keepdim=True)).clamp_min(1e-8)
    delta_rms = torch.sqrt(torch.mean(delta ** 2, dim=-1, keepdim=True)).clamp_min(1e-8)
    token_rel = delta_rms / base_rms
    token_scale = (float(rel_cap) / token_rel).clamp(max=1.0)
    out = (ref_f + delta * token_scale).to(cand_out.dtype)
    if not _STATE["warned_fusion"] and not bool(cand_ok.all()):
        _STATE["warned_fusion"] = True
        print("[Krea2 Enhancer] WARNING: fusion overflowed on some tokens (fp16?) - those tokens "
              "were left unenhanced. Lower strength, or run the text path in bf16.")

    if ckey is not None:
        cache.put(ckey, out)

    debug = None
    if collect_debug:
        out_delta = out.detach().float() - ref_f
        a, c = ref_f.flatten(), out.detach().float().flatten()
        cos = float(torch.dot(a, c) / (a.norm().clamp_min(1e-8) * c.norm().clamp_min(1e-8)))
        debug = {
            "global_multiplier": float(gmul),
            "projector_rms_ratio": _rms(cand_proj) / max(_rms(ref_proj), 1e-8),
            "output_rel_delta": _rms(out_delta) / max(_rms(ref_out), 1e-8),
            "output_cosine": cos,
            "clamp_mean": float(token_scale.mean().item()),
            "token_raw_rel_mean": float(token_rel.mean().item()),
        }
    return out, debug


# --------------------------------------------------------------------------- #
# wrapper
# --------------------------------------------------------------------------- #
_ACTIVE: set[int] = set()  # id(diffusion model) currently inside a patched call


def _patch_attr(module, name: str, fn: Callable):
    """Set module.<name> = fn; return a restore() closure."""
    had_instance = name in module.__dict__
    previous = module.__dict__.get(name)
    setattr(module, name, fn)

    def restore():
        if had_instance:
            setattr(module, name, previous)
        else:
            try:
                delattr(module, name)
            except AttributeError:
                pass

    return restore


class _ModelCall:
    """Proxy for the wrapped model call that remembers an exception raised BY THE MODEL, so the fail-safe shell can tell
    it apart from a bug in this pack's own code (model errors, OOM and interrupts must always propagate untouched)."""

    def __init__(self, inner):
        self._inner = inner
        self.error = None

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def __call__(self, *a, **k):
        try:
            return self._inner(*a, **k)
        except BaseException as e:           # noqa: BLE001 - recorded, then re-raised unchanged
            self.error = e
            raise


def _report_internal_error(tag: str, exc: BaseException) -> None:
    n = _STATE.get("internal_errors", 0) + 1
    _STATE["internal_errors"] = n
    if n > 3 and n in (10, 100, 1000, 10000, 100000):
        print(f"[{tag}] INTERNAL ERROR #{n} ({type(exc).__name__}: {exc}); the enhancer is STILL falling back to the plain model "
              "for these steps. Fix or remove it (KREA2T_STRICT=1 raises).")
    if n <= 3:
        tb = exc.__traceback__
        while tb is not None and tb.tb_next is not None:
            tb = tb.tb_next
        where = f"{os.path.basename(tb.tb_frame.f_code.co_filename)}:{tb.tb_lineno}" if tb is not None else "?"
        print(f"[{tag}] INTERNAL ERROR ({type(exc).__name__}: {exc} at {where}); this step ran WITHOUT the enhancer so "
              "your generation is not interrupted. Please report it (set KREA2T_STRICT=1 to raise instead).")


def make_wrapper(config_key: str, tag: str):
    """Build a DIFFUSION_MODEL wrapper reading its config from transformer_options[config_key].

    Fail-safe: any exception raised by this pack's own logic (never by the model) makes the step fall back to the plain
    model instead of killing the generation.  Set the environment variable KREA2T_STRICT=1 to re-raise (used by the tests)."""

    def _impl(executor, *args, **kwargs):
        opts = kwargs.get("transformer_options")
        if opts is None:
            opts = next((a for a in args if isinstance(a, dict)), {})
        cfg = opts.get(config_key)
        if not cfg or not cfg.get("enabled", True):
            return executor(*args, **kwargs)

        dm = executor.class_obj
        if id(dm) in _ACTIVE:
            return executor(*args, **kwargs)

        debug = bool(cfg.get("debug", False))
        if not is_krea2_dm(dm):
            if not _STATE.get("layout_noted"):
                _STATE["layout_noted"] = True
                print(f"[{tag}] NOTE: this diffusion model does not match the Krea2 layout this pack expects "
                      "(txtfusion/txtmlp or tap shape changed?); the node is INACTIVE and the model runs unmodified.")
            return executor(*args, **kwargs)

        rope_grid = int(cfg.get("rope_train_grid", DEFAULT_ROPE_GRID) or 0)
        if rope_grid > 0:                                  # after the layout check: never touch a non-Krea2 model
            executor = _RopeFitExecutor(executor, rope_grid)

        strength = bounded_float(cfg.get("strength", 1.0), 1.0, *STRENGTH_RANGE)
        text_scale = bounded_float(cfg.get("text_scale", 1.0), 1.0, *TEXT_SCALE_RANGE)

        progress, sigma = step_progress(opts, cfg.get("_sigma_table"))
        start = bounded_float(cfg.get("start_percent", 0.0), 0.0, 0.0, 1.0)
        end = bounded_float(cfg.get("end_percent", 1.0), 1.0, 0.0, 1.0)
        in_window = progress is None or (start <= progress <= end)
        # One envelope drives BOTH knobs.  Previously only `strength` was gated by the
        # window, so text_scale kept hitting the late (fine-detail) steps at full power.
        env = taper_factor(
            progress,
            cfg.get("taper_start", DEFAULT_TAPER_START),
            cfg.get("taper_end", DEFAULT_TAPER_END),
            cfg.get("late_floor", DEFAULT_LATE_FLOOR),
        ) * fade_in_factor(
            progress,
            cfg.get("fade_in_end", DEFAULT_FADE_IN_END),
            cfg.get("early_floor", DEFAULT_EARLY_FLOOR),
        ) if in_window else 0.0
        pscale = bounded_float(cfg.get("partial_pass_scale", DEFAULT_PARTIAL_SCALE), 1.0, 0.0, 1.0)
        if pscale < 1.0 and env > 0.0 and pass_start_progress(opts, cfg.get("_sigma_table")) > 0.05:
            env *= pscale
        eff_strength = strength * env
        text_scale = 1.0 + (text_scale - 1.0) * env
        if abs(text_scale - 1.0) < 1e-6:
            text_scale = 1.0
        if eff_strength < 1e-6:
            eff_strength = 0.0

        steer_vec = cfg.get("_steer_vec")
        steer_amt = bounded_float(cfg.get("steer_strength", 0.0), 0.0, 0.0, 3.0) * env if steer_vec is not None else 0.0
        if steer_amt < 1e-6:
            steer_amt = 0.0
        style_vec = cfg.get("_style_vec")
        style_amt = bounded_float(cfg.get("style_strength", 0.0), 0.0, 0.0, 3.0) * env if style_vec is not None else 0.0
        if style_amt < 1e-6:
            style_amt = 0.0

        # Skip-layer guidance is independent of the boost: decide it before the early exit.
        blocks = getattr(dm, "blocks", None)
        skip_scale = bounded_float(cfg.get("skip_scale", DEFAULT_SKIP_SCALE), 0.0, 0.0, 10.0)
        skip_idx: list[int] = []
        if skip_scale > 0.0 and blocks is not None and (
                progress is None or cfg.get("skip_start", DEFAULT_SKIP_START) <= progress <= cfg.get("skip_end", DEFAULT_SKIP_END)):
            skip_idx = parse_layers(cfg.get("skip_layers", DEFAULT_SKIP_LAYERS), len(blocks))

        compiled = blocks is not None and any(_is_compiled(b) for b in blocks)
        if compiled and (skip_idx or cfg.get("release_start", DEFAULT_RELEASE_START) < 1.0):
            if not _STATE["compile_noted"]:
                _STATE["compile_noted"] = True
                print(f"[{tag}] NOTE: the model is torch.compile'd (TorchCompileModel). Depth release and "
                      "skip-layer guidance patch block.forward and are DISABLED for compiled blocks.")
            skip_idx = []

        if eff_strength == 0.0 and text_scale == 1.0 and steer_amt == 0.0 and style_amt == 0.0 and not skip_idx:
            return executor(*args, **kwargs)

        profile = cfg.get("profile", DEFAULT_PROFILE_12)
        gmul = cfg.get("global_multiplier", DEFAULT_GLOBAL_MULTIPLIER)
        rel_cap = cfg.get("token_rel_cap", DEFAULT_TOKEN_REL_CAP)
        layout = cfg.get("profile_layout", "original")
        cache = _GLOBAL_CACHE if cfg.get("cache_fusion", False) else None
        dbg_counter = cfg.get("_dbg")

        txtfusion, txtmlp = dm.txtfusion, dm.txtmlp
        original_fusion_forward = txtfusion.forward
        original_mlp_forward = txtmlp.forward
        restores: list[Callable] = []

        def fusion_forward(x_in, mask=None, transformer_options=None):
            if (
                not torch.is_tensor(x_in)
                or x_in.ndim != 4
                or x_in.shape[2] != KREA2_TAP_COUNT
                or x_in.shape[3] != KREA2_TAP_DIM
            ):
                return original_fusion_forward(x_in, mask=mask, transformer_options=transformer_options)
            if steer_amt > 0.0:
                x_in = apply_steer(x_in, steer_vec, steer_amt)
            if style_amt > 0.0:
                x_in = apply_steer(x_in, style_vec, style_amt)
            if eff_strength == 0.0:
                return original_fusion_forward(x_in, mask=mask, transformer_options=transformer_options)
            out, dbg = enhanced_txtfusion(
                txtfusion, x_in, mask, transformer_options or {},
                strength=eff_strength, profile12=profile, global_multiplier=gmul,
                rel_cap=rel_cap, layout=layout, collect_debug=debug, cache=cache,
            )
            if dbg is not None and (dbg_counter is None or dbg_counter[0] < 8):
                if dbg_counter is not None:
                    dbg_counter[0] += 1
                prog = "n/a" if progress is None else f"{progress:.3f}"
                print(
                    f"[{tag}] strength={eff_strength:.3f} text_scale={text_scale:.3f} "
                    f"progress={prog} sigma={sigma:.6g} global={dbg['global_multiplier']:.6g} "
                    f"proj_ratio={dbg['projector_rms_ratio']:.4g} out_rel={dbg['output_rel_delta']:.4g} "
                    f"out_cos={dbg['output_cosine']:.5f} clamp={dbg['clamp_mean']:.4g}"
                )
            return out

        def mlp_forward(y):
            base_out = original_mlp_forward(y)
            scaled = base_out * text_scale
            # blackout guard: never hand inf/NaN to the DiT because of the scale
            return torch.where(torch.isfinite(scaled), scaled, base_out)

        # Depth release plan (only meaningful when text_scale != 1 and the model has a plain block list)
        plan = None
        if text_scale != 1.0 and blocks is not None and not compiled:
            try:
                plan = release_plan(len(blocks), cfg.get("release_start", DEFAULT_RELEASE_START),
                                    cfg.get("release_span", DEFAULT_RELEASE_SPAN))
            except TypeError:
                plan = None
        delta_cap = bounded_float(cfg.get("delta_cap", DEFAULT_DELTA_CAP), 0.0, 0.0, 2.0)

        if (plan is not None or cfg.get("skip_scale", 0.0) > 0.0) and not _STATE.get("nag_noted"):
            for w_ in getattr(executor, "wrappers", []) or []:
                nm = str(getattr(w_, "__name__", "") or getattr(getattr(w_, "func", None), "__name__", ""))
                if "nag" in nm.lower():
                    _STATE["nag_noted"] = True
                    print(f"[{tag}] NOTE: a NAG wrapper is active. NAG runs its own block loop, so the depth "
                          "release (release_start < 1) and skip-layer guidance have no effect while NAG is enabled.")
                    break

        anchor = None
        if delta_cap > 0.0:
            anchor = executor(*args, **kwargs)        # natural prediction, enhancer fully off

        _ACTIVE.add(id(dm))
        try:
            if text_scale != 1.0:
                restores.append(_patch_attr(txtmlp, "forward", mlp_forward))
            if eff_strength != 0.0 or steer_amt > 0.0 or style_amt > 0.0:
                restores.append(_patch_attr(txtfusion, "forward", fusion_forward))
            if plan is not None:
                first, count = plan
                ratio = text_scale ** (-1.0 / count)
                for bi in range(first, first + count):
                    blk = blocks[bi]
                    restores.append(_patch_attr(blk, "forward", make_release_forward(blk.forward, ratio)))
            result = executor(*args, **kwargs)
            if skip_idx:
                for bi in skip_idx:
                    restores.append(_patch_attr(blocks[bi], "forward", lambda x, *a, **k: x))
                skipped = executor(*args, **kwargs)
                if torch.is_tensor(result) and torch.is_tensor(skipped) and not _non_finite(skipped):
                    if debug:
                        print(f"[{tag}] skip-layer guidance scale={skip_scale:.2f} layers={skip_idx} "
                              f"|v-v_skip|/|v|={float((result - skipped).norm() / result.norm().clamp_min(1e-8)):.3f}")
                    result = result + skip_scale * (result - skipped)
        finally:
            for r in reversed(restores):
                r()
            _ACTIVE.discard(id(dm))

        if anchor is not None:
            if _non_finite(result):
                if _STATE["rerun_warnings"] < 5:
                    _STATE["rerun_warnings"] += 1
                    print(f"[{tag}] WARNING: non-finite output with enhancer on; using the natural prediction for this step.")
                return anchor
            guarded, st = trust_region(anchor, result, delta_cap, want_stats=debug)
            if debug and not st.get("fallback"):
                print(f"[{tag}] trust-region cap={delta_cap:.2f} |delta|/|natural| mean={st['rel_mean']:.3f} "
                      f"p95={st['rel_p95']:.3f} kept={st['kept_mean']:.3f}")
            return guarded

        # Last line of defence against a black / NaN image: if the patched step produced
        # non-finite values, redo this step with the enhancer off.
        if _non_finite(result):
            if _STATE["rerun_warnings"] < 5:
                _STATE["rerun_warnings"] += 1
                print(f"[{tag}] WARNING: non-finite output with enhancer on "
                      f"(strength={eff_strength:.3f}, text_scale={text_scale:.3f}); "
                      "re-running this step without it. Lower strength/text_scale.")
            return executor(*args, **kwargs)
        return result

    def wrapper(executor, *args, **kwargs):
        call = _ModelCall(executor)
        try:
            return _impl(call, *args, **kwargs)
        except Exception as e:                       # noqa: BLE001
            if call.error is e or os.environ.get("KREA2T_STRICT") == "1":
                raise
            _report_internal_error(tag, e)
            return executor(*args, **kwargs)

    return wrapper


# Config / wrapper keys of every node family in this pack.  Two families on one MODEL each register their own wrapper
# (the outer one wins), which is almost never what the user wants, so attach() warns once per combination.
FAMILY_KEYS = (
    "krea2t_prompt_adherence_enhancer",
    "krea2t_prompt_adherence_enhancer_advanced",
    "krea2t_prompt_adherence_enhancer_pro",
    "krea2t_prompt_adherence_enhancer_lab",
    "krea2t_prompt_adherence_enhancer_easy",
    "krea2t_modular_enhancer",
)


def _warn_mixed_families(options: dict, own_key: str, tag: str) -> None:
    """Print one note when another node family already configured this MODEL.  Never raises."""
    try:
        others = tuple(k for k in FAMILY_KEYS if k != own_key and isinstance(options, dict) and k in options)
        if not others:
            return
        seen = _STATE.setdefault("mixed_noted", set())
        combo = (own_key,) + others
        if combo in seen:
            return
        seen.add(combo)
        print(f"[{tag}] NOTE: this MODEL already carries settings from another Krea2T node family ({', '.join(others)}). "
              "Each family registers its own wrapper and the outer one wins, so the two will not combine. "
              "Use ONE family per MODEL (the modular nodes, or Advanced/Pro/Lab).")
    except Exception:
        pass


def attach(model, *, wrapper_key: str, config_key: str, tag: str, config: dict):
    """Clone `model`, store config in its transformer_options and register the wrapper."""
    import comfy.patcher_extension as pe

    patched = model.clone()
    to = patched.model_options.setdefault("transformer_options", {})
    _warn_mixed_families(to, config_key, tag)
    config.setdefault("_sigma_table", build_sigma_table(patched))
    to[config_key] = config

    if hasattr(patched, "remove_wrappers_with_key"):
        patched.remove_wrappers_with_key(pe.WrappersMP.DIFFUSION_MODEL, wrapper_key)
    to.get("wrappers", {}).get(pe.WrappersMP.DIFFUSION_MODEL, {}).pop(wrapper_key, None)

    patched.add_wrapper_with_key(pe.WrappersMP.DIFFUSION_MODEL, wrapper_key, make_wrapper(config_key, tag))
    return patched
