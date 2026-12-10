"""Krea2 Fine Tuner: texture-safe noise / grain cleanup for decoded images.

Why this is an IMAGE node and not a model patch: inside the sampler a latent cannot tell noise from texture (pores and hair
strands are high-frequency too).  After decoding, the two *can* be told apart: noise is spatially uncorrelated, texture and strands are
coherent.  The cleanup therefore

  1. denoises COLOUR (chroma) with a luma-guided filter - colour speckle is the most visible "fuzz" and carries no texture;
  2. denoises BRIGHTNESS with non-local means: every pixel is averaged only with pixels whose surrounding patch looks the same, so
     repeated structure (hair strands, edges) is kept while uncorrelated grain averages out - a plain blur cannot do that. Whatever it
     removed is then checked for spatial coherence and the coherent part (pores, fine texture) is put back (texture protection);
  3. optionally smooths ALONG strongly oriented structures (hair strands) with oriented 1-D filters, never across them.

All maths use only simple array operations so the same code runs on torch tensors in ComfyUI and on numpy arrays in the tests.
Nothing here is learned or "AI upscaling": it cannot invent detail, it can only remove what looks like noise.
"""
import math

import torch

# ----------------------------------------------------------------------------------------------------------------------------
# backend adapter (numpy for tests, torch in ComfyUI)
# ----------------------------------------------------------------------------------------------------------------------------


class _Ops:
    def __init__(self, xp):
        self.xp = xp
        self.is_torch = hasattr(xp, "cat")

    def cat(self, parts, axis):
        return self.xp.cat(parts, dim=axis) if self.is_torch else self.xp.concatenate(parts, axis=axis)

    def abs(self, a):
        return self.xp.abs(a)

    def sqrt(self, a):
        return self.xp.sqrt(a)

    def where(self, c, a, b):
        return self.xp.where(c, a, b)

    def clip(self, a, lo, hi):
        return a.clamp(lo, hi) if self.is_torch else self.xp.clip(a, lo, hi)

    def max_s(self, a, s):
        return a.clamp(min=s) if self.is_torch else self.xp.maximum(a, s)

    def exp(self, a):
        return self.xp.exp(a)

    def atan2(self, y, x):
        return self.xp.atan2(y, x) if self.is_torch else self.xp.arctan2(y, x)

    def numel(self, a):
        return int(a.numel()) if self.is_torch else int(a.size)

    def median(self, a):
        return float(a.median()) if self.is_torch else float(self.xp.median(a))

    def finite(self, a):
        """NaN -> 0, +inf -> 1, -inf -> 0: one bad pixel must never spread through the blurs and the global statistics."""
        return self.xp.nan_to_num(a, nan=0.0, posinf=1.0, neginf=0.0)

    def lo(self, a):
        return float(a.min())

    def hi(self, a):
        return float(a.max())


# ----------------------------------------------------------------------------------------------------------------------------
# 2-D building blocks (a "plane" is an (H, W) array)
# ----------------------------------------------------------------------------------------------------------------------------


def _pad(o, a, py, px):
    if py:
        a = o.cat([a[:1]] * py + [a] + [a[-1:]] * py, 0)
    if px:
        a = o.cat([a[:, :1]] * px + [a] + [a[:, -1:]] * px, 1)
    return a


def _shift(o, a, dy, dx):
    """s[y, x] = a[y + dy, x + dx] with replicated edges."""
    h, w = a.shape
    py, px = abs(dy), abs(dx)
    p = _pad(o, a, py, px)
    return p[py + dy: py + dy + h, px + dx: px + dx + w]


def _taps(sigma):
    """Normalised 1-D gaussian taps [w0, w1, ..., wr] (symmetric)."""
    r = max(1, int(math.ceil(3.0 * sigma)))
    w = [math.exp(-(k * k) / (2.0 * sigma * sigma)) for k in range(r + 1)]
    total = w[0] + 2.0 * sum(w[1:])
    return [x / total for x in w]


def _blur(o, a, sigma):
    if sigma < 0.3:
        return a
    w = _taps(sigma)
    r = len(w) - 1
    h, wd = a.shape
    p = _pad(o, a, r, r)
    hz = w[0] * p[:, r:r + wd]
    for k in range(1, r + 1):
        hz = hz + w[k] * (p[:, r - k:r - k + wd] + p[:, r + k:r + k + wd])
    out = w[0] * hz[r:r + h, :]
    for k in range(1, r + 1):
        out = out + w[k] * (hz[r - k:r - k + h, :] + hz[r + k:r + k + h, :])
    return out


def _estimate_noise(o, y):
    """Immerkaer-style noise sigma from the flattest half of the image (robust median, so texture barely biases it)."""
    u, d = _shift(o, y, -1, 0), _shift(o, y, 1, 0)
    l, r = _shift(o, y, 0, -1), _shift(o, y, 0, 1)
    ul, ur = _shift(o, y, -1, -1), _shift(o, y, -1, 1)
    dl, dr = _shift(o, y, 1, -1), _shift(o, y, 1, 1)
    resp = o.abs(4.0 * y - 2.0 * (u + d + l + r) + (ul + ur + dl + dr))
    grad = o.abs(r - l) + o.abs(d - u)
    # Perfectly flat pixels (clipped white / black backgrounds, letterbox bars) carry no noise information and would pull the
    # median to zero, silently switching the cleanup off for any image with a studio background: leave them out of the pool.
    live = resp > 1e-6
    if o.numel(resp[live]) < max(64, o.numel(resp) // 200):
        return 0.0
    gm = o.median(grad[live].reshape(-1)[::5])
    sel = resp[live & (grad <= gm)]
    if o.numel(sel) == 0:
        return 0.0
    sel = sel.reshape(-1)[::3] if o.numel(sel) > 3000 else sel
    return o.median(sel) / 0.6745 / 6.0


def _guided(o, guide, src, sigma, eps):
    """Gaussian-window guided filter (He et al.): smooths `src` but keeps edges that exist in `guide`."""
    mean_i = _blur(o, guide, sigma)
    var_i = _blur(o, guide * guide, sigma) - mean_i * mean_i
    out = []
    for p in src:
        mean_p = _blur(o, p, sigma)
        cov = _blur(o, guide * p, sigma) - mean_i * mean_p
        a = cov / (var_i + eps)
        b = mean_p - a * mean_i
        out.append(_blur(o, a, sigma) * guide + _blur(o, b, sigma))
    return out


def _nlm(o, y, sigma_n, hmul, radius, patch_sigma):
    """Non-local means on one plane.  Patch distance is gaussian-windowed and bias-corrected for the noise level, so identical
    patches get weight 1 even though noise makes them differ by ~2*sigma^2."""
    h2 = max(hmul * sigma_n, 1e-6) ** 2
    bias = 2.0 * sigma_n * sigma_n
    num = y
    den = None
    n_neighbours = (2 * radius + 1) ** 2 - 1
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy == 0 and dx == 0:
                continue
            ys = _shift(o, y, dy, dx)
            d2 = _blur(o, (y - ys) ** 2, patch_sigma)
            wgt = o.exp(-o.max_s(d2 - bias, 0.0) / h2)
            num = num + wgt * ys
            den = wgt + 1.0 if den is None else den + wgt
    return num / den, den, n_neighbours


_DIRS = ((0, 1), (1, 1), (1, 0), (1, -1))      # (dy, dx): line angles 0, 45, 90, 135 degrees (y points down)


def _line_filter(o, a, dy, dx, length):
    sigma = max(length / 2.0, 0.8)
    wts = [math.exp(-(t * t) / (2 * sigma * sigma)) for t in range(length + 1)]
    total = wts[0] + 2.0 * sum(wts[1:])
    h, w = a.shape
    n = length
    p = _pad(o, a, n, n)
    out = (wts[0] / total) * p[n:n + h, n:n + w]
    for t in range(1, length + 1):
        wt = wts[t] / total
        out = out + wt * (p[n + t * dy:n + t * dy + h, n + t * dx:n + t * dx + w] +
                          p[n - t * dy:n - t * dy + h, n - t * dx:n - t * dx + w])
    return out


def _strand_smooth(o, y, amount, length, noise_sigma, struct_sigma):
    """Smooth ALONG the dominant local orientation, only where it is strongly oriented (coherence) and clearly above the noise."""
    gx = (_shift(o, y, 0, 1) - _shift(o, y, 0, -1)) * 0.5
    gy = (_shift(o, y, 1, 0) - _shift(o, y, -1, 0)) * 0.5
    jxx, jyy, jxy = _blur(o, gx * gx, struct_sigma), _blur(o, gy * gy, struct_sigma), _blur(o, gx * gy, struct_sigma)
    trace = jxx + jyy
    coh = o.sqrt((jxx - jyy) ** 2 + 4.0 * jxy * jxy) / (trace + 1e-9)
    energy = o.sqrt(o.max_s(trace, 0.0))
    ns = max(noise_sigma, 1e-4)
    gate = o.clip((energy - 1.5 * ns) / (3.0 * ns), 0.0, 1.0) * o.clip((coh - 0.45) / 0.45, 0.0, 1.0)
    theta = 0.5 * o.atan2(2.0 * jxy, jxx - jyy)                 # dominant GRADIENT angle
    phi = (theta + math.pi / 2.0) % math.pi                      # structure (line) angle in [0, pi)
    f = phi / (math.pi / 4.0)                                    # position among the 4 directions, [0, 4)
    filt = [_line_filter(o, y, dy, dx, length) for dy, dx in _DIRS]
    along = None
    for k, fk in enumerate(filt):
        dist = o.abs(((f - k + 2.0) % 4.0) - 2.0)
        wk = o.clip(1.0 - dist, 0.0, 1.0)
        along = fk * wk if along is None else along + fk * wk
    return y + amount * gate * (along - y)


# ----------------------------------------------------------------------------------------------------------------------------
# public maths
# ----------------------------------------------------------------------------------------------------------------------------

_SS_REF = 0.5      # a pixel that found fewer than this fraction of look-alike patches counts as "unique detail"
CUSTOM = "custom"
DEFAULTS = {"strength": 1.0, "chroma_denoise": 0.5, "luma_denoise": 0.3, "texture_protect": 0.75, "hair_clean": 0.2, "noise_level": 0.0,
            "detail_protect": 0.8}
# One-click bundles. `strength` and `noise_level` stay live whatever preset is chosen. Keep this table identical to FT_PRESETS in krea2_easy.js.
PRESETS = {
    "detail first": {"chroma_denoise": 0.35, "luma_denoise": 0.2, "texture_protect": 0.85, "hair_clean": 0.1, "detail_protect": 1.0},
    "balanced": {"chroma_denoise": 0.5, "luma_denoise": 0.3, "texture_protect": 0.75, "hair_clean": 0.2, "detail_protect": 0.8},
    "clean (strong)": {"chroma_denoise": 0.7, "luma_denoise": 0.55, "texture_protect": 0.6, "hair_clean": 0.3, "detail_protect": 0.6},
    "colour speckle only": {"chroma_denoise": 0.5, "luma_denoise": 0.0, "texture_protect": 0.75, "hair_clean": 0.0, "detail_protect": 0.8},
}


def resolve_preset(preset, values):
    """`values` holds the slider values; a named preset overrides the five bundled ones, 'custom' (or anything unknown) keeps the sliders."""
    out = dict(values)
    bundle = PRESETS.get(str(preset).strip().lower() if preset is not None else CUSTOM)
    if bundle:
        out.update(bundle)
    return out


def finetune_planes(o, r, g, b, strength=1.0, chroma_denoise=0.5, luma_denoise=0.3, texture_protect=0.75,
                    hair_clean=0.2, noise_level=0.0, detail_protect=0.8):
    """r, g, b: (H, W) planes in [0, 1].  Returns (r, g, b) cleaned planes."""
    h, w = r.shape
    strength = min(max(float(strength), 0.0), 1.0)
    if strength == 0.0 or min(h, w) < 16:
        return r, g, b
    r, g, b = o.finite(r), o.finite(g), o.finite(b)
    lo = min(0.0, o.lo(r), o.lo(g), o.lo(b))
    hi = max(1.0, o.hi(r), o.hi(g), o.hi(b))
    s = min(max(max(h, w) / 2048.0, 0.5), 2.0)          # pixel scale: sigmas are defined for ~2K images
    y = 0.299 * r + 0.587 * g + 0.114 * b
    u, v = b - y, r - y

    sn = float(noise_level) if noise_level and noise_level > 0 else _estimate_noise(o, y)
    sn = min(max(sn, 0.0), 0.2)

    y2 = y
    y_guide = y
    if luma_denoise > 0 and sn > 0:
        hmul = 0.55 + 1.35 * min(max(float(luma_denoise), 0.0), 1.0)          # 0.35 -> ~1.0 x the noise sigma
        yd, den, n_nb = _nlm(o, y, sn, hmul, 2, max(0.7, 0.8 * s))
        res = y - yd                                                       # what was removed
        keep = min(max(float(texture_protect), 0.0), 1.0)
        y_guide = yd                                                       # cleanest luma: the guide for the chroma filter below
        if keep > 0:                                                       # coherent removed detail = texture, not noise: put it back
            csig = max(1.5, 1.5 * s)                                       # needs enough samples in the window to tell noise from texture
            coh = o.clip(o.abs(_blur(o, res, csig)) / (_blur(o, o.abs(res), csig) + 1e-9), 0.0, 1.0)
            yd = yd + keep * coh * res
        dp = min(max(float(detail_protect), 0.0), 1.0)
        if dp > 0:
            # Non-local means favours REPEATED structure and blurs unique detail (single pores, lashes, highlights, fabric flecks): a pixel that
            # found few look-alike patches is unique, so pull it back towards the original. (Self-similarity-driven blending.)
            unique = o.clip(1.0 - ((den - 1.0) / n_nb) / _SS_REF, 0.0, 1.0)
            yd = yd + dp * unique * (y - yd)
        y2 = yd
    if hair_clean > 0 and sn > 0:
        y2 = _strand_smooth(o, y2, min(float(hair_clean), 1.0), 3, sn, 2.0 * s)

    cm = min(max(float(chroma_denoise), 0.0), 1.0)
    if cm > 0:
        ug, vg = _guided(o, y_guide, (u, v), (1.0 + 1.0 * cm) * s, 1e-3)
        # A luma-guided filter would smear a colour edge that has no luma edge (lips against skin). Where the filter changes the
        # colour far more than the typical (noise-sized) amount, it is a real colour edge: keep the original there.
        dc = o.sqrt((u - ug) ** 2 + (v - vg) ** 2)
        typical = max(o.median(dc.reshape(-1)[::5]), 1e-5)
        edge = o.clip((dc - 2.5 * typical) / (2.5 * typical), 0.0, 1.0)
        mix = min(cm / 0.6, 1.0) * (1.0 - edge)                   # chroma_denoise >= 0.6 means a full-strength filter
        u, v = u + mix * (ug - u), v + mix * (vg - v)

    r2 = y2 + v
    b2 = y2 + u
    g2 = (y2 - 0.299 * r2 - 0.114 * b2) / 0.587
    r2, g2, b2 = (o.clip(c, lo, hi) for c in (r2, g2, b2))
    if strength < 1.0:
        r2, g2, b2 = (c0 + strength * (c1 - c0) for c0, c1 in ((r, r2), (g, g2), (b, b2)))
    return r2, g2, b2


# ----------------------------------------------------------------------------------------------------------------------------
# ComfyUI node
# ----------------------------------------------------------------------------------------------------------------------------


def _device():
    try:
        import comfy.model_management as mm

        return mm.get_torch_device()
    except Exception:
        return torch.device("cpu")


class Krea2FineTuner:
    @classmethod
    def INPUT_TYPES(cls):
        d = DEFAULTS
        return {
            "required": {
                "image": ("IMAGE",),
                "strength": ("FLOAT", {"default": d["strength"], "min": 0.0, "max": 1.0, "step": 0.05,
                                       "tooltip": "Overall mix with the untouched image (0 = off)."}),
                "chroma_denoise": ("FLOAT", {"default": d["chroma_denoise"], "min": 0.0, "max": 1.0, "step": 0.05,
                                             "tooltip": "Removes COLOUR speckle with a luma-guided filter (never touches brightness). Colour-only detail such as freckles and redness "
                                                                                    "is also made of colour, so keep this moderate."}),
                "luma_denoise": ("FLOAT", {"default": d["luma_denoise"], "min": 0.0, "max": 1.0, "step": 0.05,
                                           "tooltip": "Removes brightness grain with non-local means (averages only look-alike patches, so repeated structure such as hair strands survives)."}),
                "texture_protect": ("FLOAT", {"default": d["texture_protect"], "min": 0.0, "max": 1.0, "step": 0.05,
                                              "tooltip": "How much of the REMOVED detail that is spatially coherent (pores, fine texture) is put back. Higher = safer for "
                                                         "texture, but leaves a little more grain."}),
                "hair_clean": ("FLOAT", {"default": d["hair_clean"], "min": 0.0, "max": 1.0, "step": 0.05,
                                         "tooltip": "Smooths ALONG strongly oriented structures (hair strands), never across, and only where the structure clearly "
                                                    "stands out of the noise. 0 = off. Raise slowly and check the 'removed' output."}),
                "noise_level": ("FLOAT", {"default": d["noise_level"], "min": 0.0, "max": 0.1, "step": 0.002,
                                          "tooltip": "0 = estimate automatically from the flattest areas. Otherwise the noise sigma in 0-1 image units (try 0.01-0.03). "
                                                     "Diffusion grain is often correlated, so the auto value can read low."}),
            },
            # Appended LAST so workflows saved before these existed still load with their own slider values ('custom' = sliders decide).
            "optional": {
                "preset": ([CUSTOM, *PRESETS], {"default": CUSTOM,
                                                "tooltip": "One-click settings: 'detail first' (gentle), 'balanced', 'clean (strong)', 'colour speckle only' (brightness is not touched at all). "
                                                           "Any preset overrides chroma / luma / texture_protect / hair_clean / detail_protect; 'custom' uses the sliders. "
                                                           "strength and noise_level always apply."}),
                "detail_protect": ("FLOAT", {"default": d["detail_protect"], "min": 0.0, "max": 1.0, "step": 0.05,
                                             "tooltip": "Keeps UNIQUE detail (a single pore, lash, highlight or fabric fleck): pixels that find few look-alike patches are pulled back "
                                                        "to the original. 1 = protect most, 0 = off. Costs a little noise removal."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("image", "removed")
    OUTPUT_TOOLTIPS = ("The cleaned image.", "What was removed, around mid-grey and amplified x8. Noise should look like fine speckle; if skin pores or "
                                             "hair strands are visible here, lower luma_denoise / hair_clean or raise texture_protect.")
    FUNCTION = "apply"
    CATEGORY = "Krea2/image"
    DESCRIPTION = ("Texture-safe grain/noise cleanup after decoding: chroma speckle, luma grain below the measured noise level, and optional "
                   "strand-aligned smoothing. Pick a preset for one-click use. Run it BEFORE any sharpening so the sharpener does not amplify noise.")

    def apply(self, image, strength=1.0, chroma_denoise=0.5, luma_denoise=0.3, texture_protect=0.75, hair_clean=0.2, noise_level=0.0,
              preset=CUSTOM, detail_protect=0.8):
        if image is None or image.ndim != 4 or image.shape[-1] < 3 or (strength <= 0.0):
            return (image, image * 0.0 + 0.5 if image is not None else image)
        v = resolve_preset(preset, {"chroma_denoise": chroma_denoise, "luma_denoise": luma_denoise, "texture_protect": texture_protect,
                                    "hair_clean": hair_clean, "detail_protect": detail_protect})
        kw = dict(strength=strength, noise_level=noise_level, **v)
        o = _Ops(torch)
        dev = _device()
        outs, removed = [], []
        if not bool(torch.isfinite(image).all()):
            print("[Krea2 Fine Tuner] the incoming image contains NaN/inf (often a half-precision VAE decode overflow); "
                  "those values are replaced before cleaning. Check your VAE precision.")
        for i in range(image.shape[0]):
            src = image[i].float()
            try:
                work = src.to(dev)
                planes = finetune_planes(o, work[..., 0], work[..., 1], work[..., 2], **kw)
                res = torch.stack(planes, dim=-1).to(src.device)
            except Exception as e:                       # e.g. out of memory on the GPU: retry once on the CPU
                if dev.type == "cpu":
                    raise
                print(f"[Krea2 Fine Tuner] {type(e).__name__} on {dev}; retrying on CPU.")
                work = src.cpu()
                planes = finetune_planes(o, work[..., 0], work[..., 1], work[..., 2], **kw)
                res = torch.stack(planes, dim=-1).to(src.device)
            full = src.clone()
            full[..., :3] = res
            outs.append(full.to(image.dtype))
            diff = ((src[..., :3] - res) * 8.0 + 0.5).clamp(0.0, 1.0)
            removed.append(diff.to(image.dtype))
        out = torch.stack(outs, dim=0)
        if image.shape[-1] > 3:                          # keep any extra channel as it was
            out[..., 3:] = image[..., 3:]
        return (out, torch.stack(removed, dim=0))


NODE_CLASS_MAPPINGS = {"Krea2FineTuner": Krea2FineTuner}
NODE_DISPLAY_NAME_MAPPINGS = {"Krea2FineTuner": "Krea2 Fine Tuner (texture-safe denoise)"}
