"""
Frequency Separation Skin Smoother — ComfyUI custom node  (v5.4)
----------------------------------------------------------------
v5.3 fixes two bugs found by auditing v5.2's OWN fixes harder rather than
assuming they were correct:

  1. CORRECTNESS FIX -- v5.2's NaN/Inf guard checked the whole batch tensor
     at once (torch.isfinite(image).all()). Reproduced the real cost of
     that: in a 2-image batch where only ONE image was NaN, the other,
     perfectly good image also got skipped entirely -- one bad apple
     silently spoiled the whole batch's processing. Now checked per-image;
     good images in a mixed batch are still fully processed (via a
     recursive call on just the finite subset), only the bad one(s) pass
     through untouched. Verified with the bad image in the middle of a
     3-image batch too, not just at an edge.
  2. CORRECTNESS FIX -- the v5.2 guard only checked `image`, never `mask`.
     Reproduced: NaN arriving through the mask input (image itself
     completely fine) still poisoned the final output, because
     torch.clamp does NOT remove NaN (clamp(NaN) is still NaN). Fixed by
     sanitizing the mask (nan_to_num, treating unknown/corrupt regions as
     "keep original" per the mask's own documented semantics) before the
     clamp.

v5.2 fixed two earlier crash/correctness bugs found via targeted stress-
testing of degenerate inputs (not typical images):

  1. CRASH FIX -- detail_protect_mask's Sobel edge-detection convolution
     used a hardcoded, unguarded F.pad(..., (1,1,1,1)), unlike every other
     padding call in this file. Reproduced: any image with a 1px-tall or
     1px-wide dimension crashed here, and since edge_protect=True is the
     DEFAULT, this was live in the normal configuration, not an obscure
     path. Fixed: pad is now safety-clamped like everywhere else, and
     images too small for a 3x3 Sobel kernel to say anything meaningful
     (h<3 or w<3) now return an all-zero "nothing to protect" mask instead
     of attempting the convolution at all.
  2. CORRECTNESS FIX -- non-finite (NaN/Inf) input, e.g. from an upstream
     sampler that diverged, previously reached the FFT-based passes and
     silently turned into a fully-NaN *entire* output image (the FFT mixes
     global frequency content, so one bad pixel corrupts everything) while
     printing a raw, confusing "Intel oneMKL ERROR" to the console from
     torch.linalg.lstsq. Fixed: non-finite input is now detected up front
     and passed through completely unchanged -- confirmed this preserves
     a partially-valid image's good half untouched, instead of the NaN
     spreading to consume the whole frame.

v5 adds a fix for a DIFFERENT class of artifact than anything v1-v4
targeted, found via direct FFT diagnosis of a real reported case: a fine
diagonal "weave/grid texture" across skin and other detailed areas.

Diagnosis (verified, not assumed): this is NOT a periodic/checkerboard
defect -- applying the existing narrow-band notch filter directly to the
affected output changed it by <0.2%, and its power spectrum shows a
diffuse dot-lattice spread across nearly the whole band rather than an
isolated spike. It IS the textbook signature of oversharpening/ringing:
the image's own power spectrum falls off naturally (measured slope -2.8)
up to ~0.28 cycles/px, then reverses and sits 2-3x above that trend all
the way to Nyquist. A downstream contrast-adaptive sharpen pass is the
most likely source, since the effect is strong on high-local-contrast
detail and absent on blurred/flat regions.

NEW in v5:
  - `broadband_dering()` -- fits the image's own natural low/mid-frequency
    falloff trend and gently pulls only the statistically-excess
    high-frequency energy back toward it, self-gating exactly like the
    existing notch filter (a spectrum that already falls off naturally is
    returned bit-for-bit unmodified). Exposed as `reduce_broadband_ringing`
    (default on) plus advanced tunables.
  - This is a genuinely different tool from `periodic_notch_cleanup`
    (narrow isolated spikes) and both now run as part of the cleanup
    stage, since they catch different artifact shapes and can coexist.
  - IMPORTANT (see the paired workflow update): a de-ring stage can only
    fix ringing that already exists BEFORE it runs. If a sharpen node
    runs after this node in the graph, it can reintroduce the same
    ringing downstream of every fix in this file. The companion workflow
    now (a) lowers the sharpen node's strength at the source, and (b)
    places a second instance of this node, in cleanup-only mode, AFTER
    the sharpener as a final safety net -- see workflow changelog.

v4.1 fixes two real regressions introduced by v4's own hardening pass,
found on a second self-audit (each independently reproduced, not just
inspected):

  1. CORRECTNESS FIX (real bug, not theoretical) -- v4's per-round
     optimization to build the notch attenuation mask once per image
     (instead of once per channel) took the half-spectrum width
     (W//2+1) instead of the real width W, then tried to reconstruct W
     from it to decide whether a Nyquist column exists. That's not
     invertible: W=6 and W=7 both produce a half-width of 4. Reproduced:
     for W=7 (odd -- no Nyquist column should exist), the reconstruction
     silently claimed one did and mirror-notched an unrelated frequency
     column that has no actual conjugate, on every odd-width image.
     Fixed by threading the real W through instead of ever
     reconstructing it.
  2. QUALITY FIX -- gaussian_blur's tiny-image safety clamp (added in
     v4) forced both the horizontal and vertical blur passes down to
     whichever axis was more restrictive, even when only one axis was
     actually small. A wide-but-short image lost blur quality on its
     long axis for no reason. Each axis now gets its own independently
     clamped radius.
  3. ROBUSTNESS -- `notch_bandwidth` (the resolution-independent notch
     width introduced in v4) is now an exposed advanced widget instead
     of a hardcoded constant, consistent with the other tunables.

v4 was a hardening pass driven by a microscopic audit of v3. v3's
detection/removal *logic* was correct; v4 fixes everything around it
that could still break the node in production:

  FIXES IN v4 (each one is a reproduced, not theoretical, failure):

  1. CRASH FIX — torch.quantile() hard-caps at 16,777,216 elements
     (confirmed: 17M-element tensor throws "quantile() input tensor
     is too large"). detail_protect_mask() now subsamples the
     gradient map before calling quantile() whenever it would exceed
     that cap, so edge_protect can no longer crash at high output
     resolutions/megapixel targets. The threshold estimate from a
     large random subsample is statistically equivalent for this
     purpose (it's just picking a percentile cutoff).

  2. CRASH FIX — gaussian_blur's reflect-pad radius was not clamped
     to the image dimension (confirmed: a 10x10 tensor with the
     default split_radius=6 throws "Padding size should be less
     than the corresponding input dimension"). Both gaussian_blur
     and the median blur now clamp their pad/kernel size to what the
     image can actually support, so the node can no longer crash on
     small/thumbnail inputs -- it degrades gracefully instead.

  3. CRASH-RISK FIX — torch.fft.rfft2/irfft2 do not support float16
     (confirmed: "Unsupported dtype Half"). periodic_notch_cleanup
     now computes in float32 internally regardless of input dtype
     and casts back to the original dtype on return, so an fp16
     IMAGE tensor (autocast pipelines, or a future upstream node
     change) can no longer hard-crash this node.

  4. CORRECTNESS FIX — notch removal is now genuinely resolution-
     independent, matching what the docstring already claimed.
     v3 used a fixed *bin-count* radius (4 bins), but bin spacing is
     1/H and 1/W, so the same bin radius is a different physical
     bandwidth (cycles/px) at different resolutions, and isotropic
     in bin-space despite H often != W. v4 takes `notch_bandwidth` in
     normalized cycles/px and converts it to an elliptical per-axis
     bin radius (bandwidth*H, bandwidth*W) at call time -- the actual
     removed frequency band is now identical in physical terms
     whether you're at 1024x1472 or 2048x2944.

  5. CORRECTNESS FIX — the mask blend ("black = keep original") now
     genuinely keeps the pixel-identical original outside the mask.
     v3 discarded the true input after cloning it into `img` and then
     used the *notch-cleaned* version as the "original" for the
     mask's black regions, silently contradicting its own tooltip.

  6. ROBUSTNESS — z_thresh, max_peaks and max_rounds (peak-detection
     sensitivity/iteration knobs) are now exposed as optional widgets
     instead of hardcoded, so differing artifact strength across
     checkpoints/decoders can be retuned without editing source.

  7. PERF — the notch attenuation mask (identical across channels)
     is now computed once per round instead of once per channel per
     round.

Install:
  ComfyUI/custom_nodes/skin_smoother/skin_smoother.py (+ __init__.py)
  Restart ComfyUI. Appears under "image/postprocessing" as
  "Frequency Separation Skin Smoother".
"""

import torch
import torch.nn.functional as F

# torch.quantile hard-fails above this many elements in one call.
_QUANTILE_MAX_ELEMENTS = 16_000_000
_QUANTILE_SUBSAMPLE = 4_000_000


# ---------------------------------------------------------------------------
# Gaussian blur
# ---------------------------------------------------------------------------

def _gaussian_kernel1d(sigma: float, radius: int, device, dtype):
    x = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    kernel = torch.exp(-(x ** 2) / (2 * sigma ** 2))
    return kernel / kernel.sum()


def _safe_reflect_pad(x: torch.Tensor, pad: int, spatial_dim_size: int) -> int:
    """Reflect-pad requires pad < the dimension it pads. Clamp so tiny
    images (thumbnails, previews) can never crash this node."""
    return max(0, min(pad, spatial_dim_size - 1))


def gaussian_blur(img: torch.Tensor, sigma: float) -> torch.Tensor:
    """img: (B,H,W,C) in [0,1]. Separable gaussian blur, sigma in pixels.
    Horizontal and vertical passes use independently-clamped radii (rather
    than forcing both axes to the smaller of the two), so a wide-but-short
    (or tall-but-narrow) image only loses quality on the axis that's
    actually too small to support the full radius, not both."""
    if sigma <= 0:
        return img
    b, h, w, c = img.shape
    radius = max(1, int(sigma * 3.0))
    rx = _safe_reflect_pad(radius, radius, w)
    ry = _safe_reflect_pad(radius, radius, h)
    x = img.permute(0, 3, 1, 2)
    if rx > 0:
        kx = _gaussian_kernel1d(sigma, rx, img.device, img.dtype).view(1, 1, 1, -1).repeat(c, 1, 1, 1)
        x = F.pad(x, (rx, rx, 0, 0), mode="reflect")
        x = F.conv2d(x, kx, groups=c)
    if ry > 0:
        ky = _gaussian_kernel1d(sigma, ry, img.device, img.dtype).view(1, 1, -1, 1).repeat(c, 1, 1, 1)
        x = F.pad(x, (0, 0, ry, ry), mode="reflect")
        x = F.conv2d(x, ky, groups=c)
    return x.permute(0, 2, 3, 1)


# ---------------------------------------------------------------------------
# Separable (pseudo) median blur -- secondary/organic-noise cleanup only.
# NOTE: this is a row-pass-then-column-pass approximation of a true 2D
# median filter, not a full 2D median. That's an intentional, documented
# trade-off -- it's only asked to mop up ordinary organic high-frequency
# noise, since the periodic/structured component is already removed by
# periodic_notch_cleanup before this ever runs.
# ---------------------------------------------------------------------------

def _median_blur_1d(x: torch.Tensor, k: int, dim: int) -> torch.Tensor:
    dim_size = x.shape[dim]
    pad = _safe_reflect_pad(k // 2, k // 2, dim_size)
    k = pad * 2 + 1
    if k < 1:
        return x
    if dim == 3:
        x_p = F.pad(x, (pad, pad, 0, 0), mode="reflect")
        windows = x_p.unfold(3, k, 1)
    else:
        x_p = F.pad(x, (0, 0, pad, pad), mode="reflect")
        windows = x_p.unfold(2, k, 1)
    return windows.median(dim=-1).values


def median_blur_separable(img: torch.Tensor, kernel: int) -> torch.Tensor:
    kernel = max(3, min(7, kernel | 1))
    x = img.permute(0, 3, 1, 2)
    x = _median_blur_1d(x, kernel, dim=3)
    x = _median_blur_1d(x, kernel, dim=2)
    return x.permute(0, 2, 3, 1)


# ---------------------------------------------------------------------------
# Frequency-domain periodic (fixed-pattern) noise removal.
# This is the actual fix for the checkerboard/grid artifact.
# ---------------------------------------------------------------------------

def _detect_periodic_peaks(lum2d: torch.Tensor, min_freq: float, z_thresh: float,
                            max_peaks: int):
    """
    lum2d: (H,W) single-channel float32 tensor.
    Returns list of (row, col) rfft-grid bin indices whose magnitude is a
    statistically significant outlier (robust z-score via median/MAD)
    among all bins at normalized frequency >= min_freq. Empty list if
    nothing clears the bar -- this is what makes the whole operation
    self-gating / a no-op on images that don't have the artifact.
    """
    h, w = lum2d.shape
    device, dtype = lum2d.device, lum2d.dtype
    wy = torch.hann_window(h, periodic=False, device=device, dtype=dtype)
    wx = torch.hann_window(w, periodic=False, device=device, dtype=dtype)
    win = wy.unsqueeze(1) * wx.unsqueeze(0)
    p = (lum2d - lum2d.mean()) * win
    spec = torch.fft.rfft2(p)
    mag = spec.abs()

    fy = torch.fft.fftfreq(h, device=device, dtype=dtype)
    fx = torch.fft.rfftfreq(w, device=device, dtype=dtype)
    fy_grid, fx_grid = torch.meshgrid(fy, fx, indexing="ij")
    freq_mag = torch.sqrt(fy_grid ** 2 + fx_grid ** 2)

    candidate = freq_mag >= min_freq
    if candidate.sum() < 8:
        return []
    vals = mag[candidate]
    med = vals.median()
    mad = (vals - med).abs().median() * 1.4826 + 1e-8
    z = torch.zeros_like(mag)
    z[candidate] = (mag[candidate] - med) / mad

    peak_mask = candidate & (z > z_thresh)
    if peak_mask.sum() == 0:
        return []
    rows, cols = torch.where(peak_mask)
    zs = z[rows, cols]
    order = torch.argsort(zs, descending=True)[:max_peaks]
    return [(int(rows[i]), int(cols[i])) for i in order]


def _build_notch_mask(h: int, w: int, peaks, radius_y: float, radius_x: float,
                       floor: float, device, dtype):
    """Build a (H, W//2+1) attenuation mask that is 1 everywhere except a
    smooth elliptical Gaussian dip (down to `floor`) around each peak bin
    and its Hermitian-required mirror (only needed for the two
    self-conjugate columns, c=0 and c=Nyquist). This mask is identical
    for every color channel of a given image/round, so it's built once
    and reused rather than recomputed per channel.

    radius_y/radius_x are given independently (in bins) so the physical
    (cycles/px) bandwidth removed is correct even when H != W.

    IMPORTANT: takes the real image width `w`, not the half-spectrum width
    (W//2+1). W//2+1 is NOT invertible -- e.g. w=6 and w=7 both give a
    half-width of 4 -- so w must never be reconstructed from wr. (This was
    a real bug in an earlier revision: it silently mis-flagged an extra
    "Nyquist" column as self-conjugate on every odd-width image, corrupting
    an unrelated frequency column that has no actual mirror.)"""
    wr = w // 2 + 1
    att = torch.ones((h, wr), device=device, dtype=dtype)
    rows_idx = torch.arange(h, device=device).view(h, 1)
    cols_idx = torch.arange(wr, device=device).view(1, wr)
    ry2 = max(radius_y, 1e-3) ** 2
    rx2 = max(radius_x, 1e-3) ** 2

    def add_notch(r0, c0):
        dr = rows_idx - r0
        dr = torch.minimum(dr.abs(), h - dr.abs())
        dc = (cols_idx - c0).abs()
        d2 = (dr.float() ** 2) / ry2 + (dc.float() ** 2) / rx2
        att.mul_(1.0 - (1.0 - floor) * torch.exp(-d2 / 2.0))

    self_conj_cols = {0}
    if w % 2 == 0:
        self_conj_cols.add(w // 2)

    for r, c in peaks:
        add_notch(r, c)
        if c in self_conj_cols:
            add_notch((h - r) % h, c)

    return att


def periodic_notch_cleanup(img: torch.Tensor, min_freq: float = 0.45,
                            z_thresh: float = 8.0, max_peaks: int = 12,
                            notch_bandwidth: float = 0.004, max_rounds: int = 3):
    """
    img: (B,H,W,C) in [0,1], any float dtype. Removes stationary, near-
    Nyquist periodic fixed-pattern noise (checkerboard/grid artifacts
    from decode+sharpen or naive upsampling) via iterative frequency-
    domain notch filtering. Self-gating: if no statistically significant
    peak is found, returns the image completely unmodified.

    notch_bandwidth is in normalized cycles/px (NOT bins), so the removed
    frequency band is identical in physical terms regardless of image
    resolution -- it is converted to a per-axis bin radius internally
    (bandwidth*H, bandwidth*W).

    Always computes internally in float32 (torch.fft does not support
    float16) and casts back to the input dtype on return, so this can't
    hard-crash on an fp16 IMAGE tensor.
    """
    in_dtype = img.dtype
    work = img.to(torch.float32) if in_dtype != torch.float32 else img.clone()

    b, h, w, c = work.shape
    radius_y = max(notch_bandwidth * h, 1.0)
    radius_x = max(notch_bandwidth * w, 1.0)

    any_removed = False
    for _ in range(max_rounds):
        did_notch_this_round = False
        for bi in range(b):
            lum = work[bi].mean(dim=-1)
            peaks = _detect_periodic_peaks(lum, min_freq, z_thresh, max_peaks)
            if not peaks:
                continue
            did_notch_this_round = True
            any_removed = True
            # Attenuation mask depends only on (peaks, h, w, radii) -- identical
            # across channels, so build it once per image instead of per channel.
            att = _build_notch_mask(h, w, peaks, radius_y, radius_x, floor=0.0,
                                     device=work.device, dtype=work.dtype)
            # Perf: torch.fft.rfft2/irfft2 batch over any leading dimension,
            # so all 3 channels transform in ONE call instead of 3 separate
            # ones -- mathematically identical (FFT is applied per-channel
            # either way; att is already shared across channels), just no
            # longer paying the Python-loop + per-call overhead 3x over.
            img_chw = work[bi].permute(2, 0, 1)          # (C,H,W)
            spec = torch.fft.rfft2(img_chw)               # (C,H,Wr)
            spec = spec * att.to(spec.dtype)               # broadcasts over C
            out_chw = torch.fft.irfft2(spec, s=(h, w))     # (C,H,W)
            work[bi] = out_chw.permute(1, 2, 0).clamp(0.0, 1.0)
        if not did_notch_this_round:
            break

    out = work.to(in_dtype) if in_dtype != torch.float32 else work
    return out, any_removed


# ---------------------------------------------------------------------------
# Broadband high-frequency de-ring.
#
# This targets a DIFFERENT class of artifact than periodic_notch_cleanup
# above. The notch filter removes narrow, isolated spectral spikes (a
# classic checkerboard/lattice defect at one or a few specific
# frequencies). It cannot help with -- and was never meant to help with --
# a diffuse, broadband elevation of high-frequency energy spread across
# an entire band (the "fine weave/grid texture" look), which is the
# signature of oversharpening/ringing (from an unsharp-mask-style filter
# such as CAS sharpening) rather than a single-frequency defect. Confirmed
# on real output: applying the notch filter to an image with this texture
# changes it by <0.2% -- the energy just isn't concentrated in a few bins
# for a notch to grab.
#
# Natural photographic images have a well-known, well-behaved power
# spectrum: power falls off smoothly and monotonically as frequency rises
# (roughly a power law, log(power) ~ -a*log(freq)+b). Oversharpening
# violates this: it pumps extra energy into a high-frequency band, so the
# spectrum stops falling and flattens out or rises again near Nyquist --
# exactly what was measured on the reported image (fit slope -2.8 up to
# ~0.28 cyc/px, then the band from ~0.30-0.48 sits 2-3x ABOVE where that
# same fitted trend line predicts it should be).
#
# This function: (1) fits the natural falloff trend from a trusted
# low/mid-frequency reference band, (2) extrapolates what the high band
# SHOULD look like if the image had no injected ringing, (3) gently pulls
# any excess in the high band back down toward that natural level. It is
# self-gating exactly like the notch filter: bands that are NOT elevated
# above the natural trend (ratio below `margin`) are left at attenuation
# 1.0 (no change), so it cannot touch genuine fine detail that follows a
# normal falloff -- only literal statistically-excess energy.
# ---------------------------------------------------------------------------

def _radial_band_attenuation(lum2d: torch.Tensor, hf_start: float, ref_start: float,
                              margin: float, max_reduction: float, strength: float,
                              nbins: int = 48):
    """Returns a 1D (nbins,) attenuation curve over radial frequency bins
    [0, 0.5], and the bin edges, so the caller can build a smooth 2D mask
    from it. Returns None if there isn't enough spectral data to fit a
    reliable reference trend (graceful no-op rather than guessing)."""
    h, w = lum2d.shape
    device = lum2d.device
    wy = torch.hann_window(h, periodic=False, device=device, dtype=lum2d.dtype)
    wx = torch.hann_window(w, periodic=False, device=device, dtype=lum2d.dtype)
    win = wy.unsqueeze(1) * wx.unsqueeze(0)
    p = (lum2d - lum2d.mean()) * win
    spec = torch.fft.rfft2(p)
    power = spec.real ** 2 + spec.imag ** 2

    fy = torch.fft.fftfreq(h, device=device, dtype=lum2d.dtype)
    fx = torch.fft.rfftfreq(w, device=device, dtype=lum2d.dtype)
    fy_grid, fx_grid = torch.meshgrid(fy, fx, indexing="ij")
    freq_mag = torch.sqrt(fy_grid ** 2 + fx_grid ** 2)

    max_f = 0.5
    bin_idx = torch.clamp((freq_mag / max_f * nbins).long(), 0, nbins - 1)
    log_power = torch.log(power + 1e-12)
    flat_bin, flat_logp = bin_idx.flatten(), log_power.flatten()
    sums = torch.zeros(nbins, device=device, dtype=lum2d.dtype)
    counts = torch.zeros(nbins, device=device, dtype=lum2d.dtype)
    sums.scatter_add_(0, flat_bin, flat_logp)
    counts.scatter_add_(0, flat_bin, torch.ones_like(flat_logp))
    mean_logp = sums / counts.clamp_min(1)
    bin_centers = (torch.arange(nbins, device=device, dtype=lum2d.dtype) + 0.5) / nbins * max_f

    ref_lo = max(1, int(ref_start / max_f * nbins))
    ref_hi = max(ref_lo + 3, int(hf_start / max_f * nbins))
    ref_bins = torch.arange(ref_lo, min(ref_hi, nbins), device=device)
    valid = counts[ref_bins] > 5
    ref_bins = ref_bins[valid]
    if ref_bins.numel() < 4:
        return None, None  # not enough spectral data to trust a fit -- no-op

    x = torch.log(bin_centers[ref_bins].clamp_min(1e-4))
    y = mean_logp[ref_bins]
    A = torch.stack([x, torch.ones_like(x)], dim=1)
    try:
        sol = torch.linalg.lstsq(A, y.unsqueeze(1)).solution.flatten()
    except Exception:
        return None, None  # degenerate fit (e.g. near-constant spectrum) -- no-op
    a, b = sol[0], sol[1]

    expected_logp = a * torch.log(bin_centers.clamp_min(1e-4)) + b
    excess_ratio = torch.exp(mean_logp - expected_logp).clamp_min(1.0)

    atten_target = torch.where(excess_ratio > margin,
                                torch.sqrt(margin / excess_ratio),
                                torch.ones(nbins, device=device, dtype=lum2d.dtype))
    atten_target = atten_target.clamp_min(max_reduction)
    hf_mask = bin_centers >= hf_start
    atten_1d = torch.where(hf_mask, 1.0 - strength * (1.0 - atten_target),
                            torch.ones(nbins, device=device, dtype=lum2d.dtype))
    return atten_1d, bin_centers


def broadband_dering(img: torch.Tensor, hf_start: float = 0.30, ref_start: float = 0.06,
                      margin: float = 1.15, max_reduction: float = 0.4,
                      strength: float = 0.6, transition: float = 0.04):
    """
    img: (B,H,W,C) in [0,1], any float dtype (internally computed in fp32).
    Corrects diffuse oversharpening/ringing ("fine weave/grid texture" from
    an unsharp-style sharpen pass) by comparing the image's actual
    high-frequency power against what its OWN low/mid-frequency falloff
    trend predicts, and gently pulling only the statistically-excess part
    back down. Self-gating: images whose spectrum already falls off
    naturally are returned unmodified.

    The attenuation curve is built once from luminance and applied
    identically to every channel (rather than fit per-channel) to avoid
    introducing color fringing at the band edge.

    `transition` (cycles/px) smooths the boundary at hf_start with a raised
    -cosine ramp -- a hard cutoff there would itself inject a new ringing
    artifact at that frequency, which would be self-defeating.
    """
    in_dtype = img.dtype
    work = img.to(torch.float32) if in_dtype != torch.float32 else img.clone()
    b, h, w, c = work.shape
    any_corrected = False

    for bi in range(b):
        lum = work[bi].mean(dim=-1)
        atten_1d, bin_centers = _radial_band_attenuation(
            lum, hf_start=hf_start, ref_start=ref_start, margin=margin,
            max_reduction=max_reduction, strength=strength,
        )
        if atten_1d is None or torch.allclose(atten_1d, torch.ones_like(atten_1d)):
            continue  # nothing statistically elevated -- leave this image untouched
        any_corrected = True

        # Smooth the curve across the hf_start boundary so there's no
        # instantaneous jump (which would itself inject a mild artifact at
        # that exact frequency -- self-defeating). sigma in bins, derived
        # from `transition` (cycles/px).
        nbins = atten_1d.shape[0]
        bin_w = 0.5 / nbins
        sigma_bins = max(0.6, transition / bin_w)
        krad = max(1, int(sigma_bins * 3))
        kx = torch.arange(-krad, krad + 1, device=atten_1d.device, dtype=atten_1d.dtype)
        kern = torch.exp(-(kx ** 2) / (2 * sigma_bins ** 2))
        kern = kern / kern.sum()
        padded = F.pad(atten_1d.view(1, 1, -1), (krad, krad), mode="replicate")
        atten_1d = F.conv1d(padded, kern.view(1, 1, -1)).view(-1)

        device, dtype = work.device, work.dtype
        fy = torch.fft.fftfreq(h, device=device, dtype=dtype)
        fx = torch.fft.rfftfreq(w, device=device, dtype=dtype)
        fy_grid, fx_grid = torch.meshgrid(fy, fx, indexing="ij")
        freq_mag = torch.sqrt(fy_grid ** 2 + fx_grid ** 2)

        # Bilinearly interpolate the (now pre-smoothed) 1D bin curve onto
        # the exact continuous 2D frequency grid.
        max_f = 0.5
        pos = (freq_mag.clamp(0, max_f) / bin_w - 0.5).clamp(0, nbins - 1)
        lo = pos.floor().long().clamp(0, nbins - 1)
        hi = (lo + 1).clamp(0, nbins - 1)
        frac = (pos - lo.to(pos.dtype)).clamp(0, 1)
        att_2d = atten_1d[lo] * (1 - frac) + atten_1d[hi] * frac

        # Perf: same channel-batching as periodic_notch_cleanup -- one
        # rfft2/irfft2 call across all 3 channels instead of 3 separate
        # calls, mathematically identical since att_2d is already shared.
        img_chw = work[bi].permute(2, 0, 1)
        spec = torch.fft.rfft2(img_chw)
        spec = spec * att_2d.to(spec.dtype)
        out_chw = torch.fft.irfft2(spec, s=(h, w))
        work[bi] = out_chw.permute(1, 2, 0).clamp(0.0, 1.0)

    out = work.to(in_dtype) if in_dtype != torch.float32 else work
    return out, any_corrected


# ---------------------------------------------------------------------------
# Edge/detail protect mask -- computed on already-notch-cleaned image.
# ---------------------------------------------------------------------------

_SOBEL_X = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
_SOBEL_Y = [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]


def _safe_quantile(flat: torch.Tensor, q: float) -> torch.Tensor:
    """torch.quantile hard-fails above ~16.7M elements per call (verified:
    16,777,216 passes, 17,000,000 raises "quantile() input tensor is too
    large"). Subsample when the tensor would exceed the cap -- a large
    random subsample gives a statistically equivalent percentile estimate
    for this purpose (picking a soft threshold, not an exact statistic)."""
    n = flat.shape[-1]
    if n > _QUANTILE_MAX_ELEMENTS:
        b = flat.shape[0]
        idx = torch.randint(0, n, (b, _QUANTILE_SUBSAMPLE), device=flat.device)
        flat = torch.gather(flat, 1, idx)
    return torch.quantile(flat.float(), q, dim=1, keepdim=True)


def detail_protect_mask(img: torch.Tensor, sensitivity: float) -> torch.Tensor:
    """img: (B,H,W,C) in [0,1]. Returns (B,H,W,1) soft mask, ~1 on real
    structural edges (protect), ~0 on flat/noisy areas (safe to smooth
    hard). IMPORTANT: caller must pass an image that has already had
    periodic_notch_cleanup applied, or this will conflate fixed-pattern
    noise gradient with real edges (this was the v2 bug)."""
    b, h, w, c = img.shape

    # A 3x3 Sobel kernel needs at least a 3x3 input to produce any output at
    # all. A degenerate 1px-tall/wide strip has no meaningful 2D gradient
    # concept anyway, so skip edge detection entirely rather than crash --
    # "nothing to protect" (all-zero mask) is the correct, safe answer here,
    # not an error.
    if h < 3 or w < 3:
        return torch.zeros((b, h, w, 1), device=img.device, dtype=img.dtype)

    lum = (
        0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
        if c >= 3 else img[..., 0]
    ).unsqueeze(1)

    kx = torch.tensor(_SOBEL_X, device=img.device, dtype=img.dtype).view(1, 1, 3, 3)
    ky = torch.tensor(_SOBEL_Y, device=img.device, dtype=img.dtype).view(1, 1, 3, 3)
    pad_h = _safe_reflect_pad(1, 1, h)
    pad_w = _safe_reflect_pad(1, 1, w)
    lum_p = F.pad(lum, (pad_w, pad_w, pad_h, pad_h), mode="reflect")
    gx = F.conv2d(lum_p, kx)
    gy = F.conv2d(lum_p, ky)
    grad = torch.sqrt(gx * gx + gy * gy + 1e-8)

    grad_flat = grad.flatten(1)
    protect_fraction = 0.05 + 0.35 * float(max(0.0, min(1.0, sensitivity)))
    q = _safe_quantile(grad_flat, 1.0 - protect_fraction).to(grad.dtype)
    q = q.view(b, 1, 1, 1).clamp_min(1e-6)

    soft = torch.sigmoid((grad - q) / (q * 0.35 + 1e-6))
    soft = soft.permute(0, 2, 3, 1)
    soft = gaussian_blur(soft, sigma=1.5)
    return soft.clamp(0.0, 1.0)


class FrequencySeparationSkinSmoother:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "split_radius": ("FLOAT", {"default": 6.0, "min": 0.5, "max": 40.0, "step": 0.5,
                    "tooltip": "Gaussian sigma for low/high frequency split (organic texture, not the grid artifact)."}),
                "smoothing_radius": ("FLOAT", {"default": 2.0, "min": 0.0, "max": 20.0, "step": 0.25,
                    "tooltip": "Blur applied to the high-frequency (texture) layer before recombining."}),
                "strength": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Blend between original (0) and fully smoothed (1) for the organic-noise pass."}),
                "remove_periodic_noise": ("BOOLEAN", {"default": True,
                    "tooltip": "PRIMARY fix. Auto-detects and surgically removes stationary checkerboard/grid "
                               "artifacts (from decode+sharpen or naive latent upscaling) in the frequency "
                               "domain. Resolution independent (removed bandwidth is defined in cycles/px, "
                               "not fixed pixel/bin radius), self-gating (does nothing if no such artifact "
                               "is present), and cannot touch real detail because it only ever acts at "
                               "frequencies above min_notch_freq."}),
                "min_notch_freq": ("FLOAT", {"default": 0.45, "min": 0.30, "max": 0.5, "step": 0.01,
                    "tooltip": "Lowest normalized frequency (cycles/px) eligible for removal. 0.5 = Nyquist "
                               "(period 2px) only. Default 0.45 (period<=2.2px) leaves real fine detail "
                               "(measured >=2.9px period on real hair/fabric) completely untouched. Do not "
                               "lower this unless you have verified your real detail's period on an FFT."}),
                "edge_protect": ("BOOLEAN", {"default": True,
                    "tooltip": "Auto-detect real edges/detail and reduce the organic-noise smoothing pass "
                               "there, so wide/full shots don't lose detail."}),
                "edge_sensitivity": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05}),
                "median_cleanup": ("BOOLEAN", {"default": True,
                    "tooltip": "Secondary median filter on the high-frequency band for ordinary organic "
                               "noise. The periodic grid artifact is handled by remove_periodic_noise, not this."}),
                "median_kernel": ("INT", {"default": 3, "min": 3, "max": 7, "step": 2}),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "Optional. White = apply smoothing, black = keep the exact original pixel."}),
                "notch_sensitivity": ("FLOAT", {"default": 8.0, "min": 3.0, "max": 20.0, "step": 0.5,
                    "tooltip": "Advanced. Robust z-score threshold a frequency-domain peak must clear to be "
                               "treated as periodic noise. Lower = more aggressive (may catch weaker/secondary "
                               "harmonics, small false-positive risk). Higher = more conservative."}),
                "max_notch_peaks": ("INT", {"default": 12, "min": 1, "max": 64, "step": 1,
                    "tooltip": "Advanced. Max number of frequency peaks removed per round. Raise this if a "
                               "single pass isn't fully clearing a strong/dense checkerboard artifact."}),
                "max_notch_rounds": ("INT", {"default": 3, "min": 1, "max": 8, "step": 1,
                    "tooltip": "Advanced. Iterations of peak-detect-and-remove. Each round catches weaker "
                               "secondary peaks left by the previous one; stops early once none remain."}),
                "notch_bandwidth": ("FLOAT", {"default": 0.004, "min": 0.0005, "max": 0.02, "step": 0.0005,
                    "tooltip": "Advanced. Width of each removed frequency notch, in normalized cycles/px "
                               "(NOT pixels or bins) -- this is what makes removal strength genuinely "
                               "resolution-independent: the same physical bandwidth is removed whether the "
                               "image is 1024px or 2048px on a side. Raise slightly if a strong/dense "
                               "checkerboard leaves faint residue; lower if real fine detail near the notch "
                               "frequency starts to look softened."}),
                "reduce_broadband_ringing": ("BOOLEAN", {"default": True,
                    "tooltip": "Fixes a DIFFERENT problem than remove_periodic_noise above: diffuse "
                               "oversharpening/ringing (a fine weave/grid TEXTURE spread across a band of "
                               "frequencies, usually from a sharpen node elsewhere in the workflow) rather "
                               "than an isolated checkerboard spike. Compares the image's own high-frequency "
                               "energy against what its own natural low/mid-frequency falloff trend predicts, "
                               "and only pulls down the statistically-excess part. Self-gating: images that "
                               "already fall off naturally are left bit-for-bit unmodified. NOTE: this can "
                               "only remove ringing that exists before this node runs -- if you have a sharpen "
                               "node AFTER this one in your graph, also add a second instance of this node "
                               "(cleanup options only) after the sharpener, or the sharpener will reintroduce it."}),
                "broadband_hf_start": ("FLOAT", {"default": 0.30, "min": 0.15, "max": 0.45, "step": 0.01,
                    "tooltip": "Advanced. Frequency (cycles/px) above which energy is checked against the "
                               "natural falloff trend. Lower = catches ringing that starts earlier/lower-"
                               "frequency (stronger effect, more risk to real fine detail); higher = more "
                               "conservative."}),
                "broadband_strength": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Advanced. How much of the detected excess high-frequency energy to remove. "
                               "0 = off, 1 = pull excess fully down to the predicted natural level."}),
                "broadband_max_reduction": ("FLOAT", {"default": 0.4, "min": 0.05, "max": 1.0, "step": 0.05,
                    "tooltip": "Advanced. Safety floor: never attenuate the high-frequency band's amplitude "
                               "below this fraction of original, no matter how strong the detected excess is. "
                               "Prevents over-aggressive settings from flattening real fine detail."}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "run"
    CATEGORY = "image/postprocessing"

    def run(self, image, split_radius, smoothing_radius, strength,
            remove_periodic_noise=True, min_notch_freq=0.45,
            edge_protect=True, edge_sensitivity=0.5,
            median_cleanup=True, median_kernel=3, mask=None,
            notch_sensitivity=8.0, max_notch_peaks=12, max_notch_rounds=3,
            notch_bandwidth=0.004, reduce_broadband_ringing=True,
            broadband_hf_start=0.30, broadband_strength=0.6, broadband_max_reduction=0.4):

        original = image  # true, untouched input -- kept for the mask's "black = original" promise

        # v5.3 fix: the v5.2 guard checked non-finiteness across the WHOLE
        # batch tensor at once. Reproduced the actual bug this causes: in a
        # 2-image batch where only one image is NaN, the OTHER, perfectly
        # good image also got skipped entirely -- one bad apple silently
        # spoiled the whole batch's processing instead of just the bad one.
        # Now checked per-image, and only the bad image(s) are passed
        # through untouched; good images in the same batch are still fully
        # processed via a recursive call on just the finite subset.
        finite_per_image = torch.isfinite(image).flatten(1).all(dim=1)
        if not finite_per_image.all():
            if not finite_per_image.any():
                return (image,)  # every image in the batch is non-finite
            good_idx = finite_per_image.nonzero(as_tuple=True)[0]
            good_mask = mask[good_idx] if (mask is not None and mask.shape[0] == image.shape[0]) else mask
            good_out, = self.run(
                image[good_idx], split_radius, smoothing_radius, strength,
                remove_periodic_noise, min_notch_freq, edge_protect, edge_sensitivity,
                median_cleanup, median_kernel, good_mask,
                notch_sensitivity, max_notch_peaks, max_notch_rounds, notch_bandwidth,
                reduce_broadband_ringing, broadband_hf_start, broadband_strength, broadband_max_reduction,
            )
            out = image.clone()
            out[good_idx] = good_out
            return (out,)

        # v4 fix: run the whole pipeline in float32. torch.fft (used by the
        # notch filter) doesn't support float16 at all, and separately,
        # float16 conv2d (used by gaussian_blur) has no fast path on CPU and
        # can hang/stall rather than error. Cast back to the input dtype on
        # the way out so callers see no difference either way.
        in_dtype = image.dtype
        img = image.to(torch.float32) if in_dtype != torch.float32 else image.clone()

        # STEP 1 (primary fix): remove stationary periodic/checkerboard
        # noise in the frequency domain, before anything else touches
        # the image. Self-gating: no-op if nothing significant is found.
        if remove_periodic_noise:
            img, _ = periodic_notch_cleanup(
                img, min_freq=min_notch_freq, z_thresh=notch_sensitivity,
                max_peaks=max_notch_peaks, max_rounds=max_notch_rounds,
                notch_bandwidth=notch_bandwidth,
            )

        # STEP 1b (also primary): fix diffuse oversharpening/ringing --
        # a different artifact shape than the isolated spikes above, so it
        # runs as a separate, independently self-gating pass.
        if reduce_broadband_ringing:
            img, _ = broadband_dering(
                img, hf_start=broadband_hf_start, strength=broadband_strength,
                max_reduction=broadband_max_reduction,
            )

        # STEP 2: ordinary organic-noise frequency separation (secondary,
        # much gentler now that the structured component is already gone).
        # Skipped entirely when strength<=0: with strength==0 the blend below
        # is mathematically forced to `blended=img` regardless of what STEP 2
        # computes (and regardless of edge_protect), so running the low/high
        # split, median filter and extra gaussian blur would be pure wasted
        # compute -- this matters in practice: a cleanup-only instance of this
        # node (e.g. placed after a sharpener purely to catch reintroduced
        # ringing, with strength=0) now costs only the notch/de-ring passes.
        if strength > 0:
            low = gaussian_blur(img, split_radius)
            high = img - low

            if median_cleanup:
                # median first (rejects impulse-like residual noise cleanly),
                # THEN gaussian smoothing_radius polishes what's left.
                high = median_blur_separable(high, int(median_kernel))
            if smoothing_radius > 0:
                high = gaussian_blur(high, smoothing_radius)

            result = torch.clamp(low + high, 0.0, 1.0)

            # STEP 3: edge protection, computed on the ALREADY periodic-noise-
            # cleaned image, so it can't mistake the checkerboard's gradient
            # for real detail.
            if edge_protect:
                protect = detail_protect_mask(img, edge_sensitivity)
                strength_map = strength * (1.0 - protect * edge_sensitivity)
            else:
                strength_map = torch.full((img.shape[0], img.shape[1], img.shape[2], 1),
                                           float(strength), device=img.device, dtype=img.dtype)

            # Blend against the notch-cleaned image (periodic-noise removal is
            # always "in effect" even at strength=0 -- see class docstring).
            blended = img * (1.0 - strength_map) + result * strength_map
        else:
            blended = img

        if mask is not None:
            m = mask
            if m.dim() == 2:
                m = m.unsqueeze(0)
            m = m.unsqueeze(-1)
            if m.shape[1:3] != img.shape[1:3]:
                m = m.permute(0, 3, 1, 2)
                m = F.interpolate(m, size=(img.shape[1], img.shape[2]), mode="bilinear", align_corners=False)
                m = m.permute(0, 2, 3, 1)
            # v5.3 fix: NaN/Inf in the mask itself (not the image) previously
            # slipped past every guard -- torch.clamp does NOT remove NaN
            # (clamp(NaN) is still NaN), so a bad mask silently poisoned the
            # final blended output even when the image was completely fine.
            # Reproduced and confirmed fixed: sanitize before clamping.
            # nan=0.0 means an unknown/corrupt mask region defaults to
            # "keep original", matching the mask's own documented semantics.
            m = torch.nan_to_num(m, nan=0.0, posinf=1.0, neginf=0.0)
            m = torch.clamp(m, 0.0, 1.0)
            # Fixed in v4: blend against the TRUE original, not the
            # notch-cleaned `img`, so "black = keep original" is exact.
            out = original.to(torch.float32) * (1.0 - m) + blended * m
        else:
            out = blended

        if in_dtype != torch.float32:
            out = out.to(in_dtype)

        return (out,)


NODE_CLASS_MAPPINGS = {
    "FrequencySeparationSkinSmoother": FrequencySeparationSkinSmoother,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FrequencySeparationSkinSmoother": "Frequency Separation Skin Smoother",
}
