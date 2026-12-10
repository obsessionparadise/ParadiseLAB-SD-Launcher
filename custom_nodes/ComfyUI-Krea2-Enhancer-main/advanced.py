"""Advanced, Pro and Lab enhancer nodes.

* Advanced  - node ID and widget order match the original pack; adds the late-step fade (taper) widgets.  Like the
              original it defaults to NO fade (late_floor 1.0); opt in by lowering late_floor.
* Pro       - Advanced + sampling window, ceiling/clamp, custom profile, fusion cache.  Fade defaults ON (late_floor 0.0).
* Lab       - Advanced + EXPERIMENTAL features (depth release, trust region, concept steer, skip-layer
              guidance).  Fade defaults ON like Pro; every experimental feature defaults to OFF, so Lab with defaults ==
              Advanced with late_floor 0.0.
"""
from __future__ import annotations

import torch

from ._attention_weighting_layout import (
    DEFAULT_EARLY_FLOOR,
    DEFAULT_FADE_IN_END,
    DEFAULT_DELTA_CAP,
    DEFAULT_GLOBAL_MULTIPLIER,
    DEFAULT_RELEASE_SPAN,
    DEFAULT_PARTIAL_SCALE,
    DEFAULT_RELEASE_START,
    DEFAULT_ROPE_GRID,
    DEFAULT_SKIP_END,
    DEFAULT_SKIP_LAYERS,
    DEFAULT_SKIP_SCALE,
    DEFAULT_SKIP_START,
    DEFAULT_STEER_STRENGTH,
    DEFAULT_LATE_FLOOR,
    LEGACY_LATE_FLOOR,
    DEFAULT_PROFILE_12,
    DEFAULT_TAPER_END,
    DEFAULT_TAPER_START,
    DEFAULT_TOKEN_REL_CAP,
    STRENGTH_RANGE,
    TEXT_SCALE_RANGE,
    attach,
    bounded_float,
    parse_profile,
    guard_inputs,
    natural_light_grade,
    NATURAL_LIGHT_DEFAULTS,
    scope_config,
    scope_inputs,
    skip_config,
    skip_inputs,
    steer_config,
    steer_inputs,
    style_config,
    style_inputs,
    taper_inputs,
)
from .attention_weighted_phrase import CATEGORY, ComfyUIKrea2TEnhancer, taper_config


class Krea2TEnhancerAdvanced(ComfyUIKrea2TEnhancer):
    """Adds text_scale: multiplier on fused text tokens right after txtmlp.  Default fade: none (as in the original pack)."""

    TAG = "Krea2TEnhancerAdvanced"
    KEY = "krea2t_prompt_adherence_enhancer_advanced"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "enabled": ("BOOLEAN", {"default": True}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "text_scale": ("FLOAT", {"default": 1.0, "min": 0.25, "max": 4.0, "step": 0.05}),
                "debug": ("BOOLEAN", {"default": False}),
            },
            "optional": taper_inputs(LEGACY_LATE_FLOOR),
        }

    def apply(self, model, enabled=True, strength=1.0, text_scale=1.0, debug=False,
              late_floor=LEGACY_LATE_FLOOR, taper_start=DEFAULT_TAPER_START, taper_end=DEFAULT_TAPER_END,
              early_floor=DEFAULT_EARLY_FLOOR, fade_in_end=DEFAULT_FADE_IN_END):
        cfg = {
            "enabled": bool(enabled),
            "strength": bounded_float(strength, 1.0, *STRENGTH_RANGE),
            "text_scale": bounded_float(text_scale, 1.0, *TEXT_SCALE_RANGE),
            "debug": bool(debug),
            "_dbg": [0],
            **taper_config(late_floor, taper_start, taper_end, early_floor, fade_in_end, LEGACY_LATE_FLOOR),
        }
        patched = attach(model, wrapper_key=self.KEY, config_key=self.KEY, tag=self.TAG, config=cfg)
        if debug:
            print(f"[{self.TAG}] attached enabled={enabled} strength={cfg['strength']:.3f} "
                  f"text_scale={cfg['text_scale']:.3f} late_floor={cfg['late_floor']:.2f} "
                  f"taper={cfg['taper_start']:.2f}-{cfg['taper_end']:.2f}")
        return (patched,)


class Krea2TEnhancerLab(Krea2TEnhancerAdvanced):
    """Advanced + EXPERIMENTAL features. All experimental widgets default to OFF (Lab == Advanced with late_floor 0.0 until you
    turn something on).  Change ONE experimental setting at a time on a fixed seed to see what it does.

    * release_start/release_span - depth release (text stream shrinks back to normal size mid-network)
    * delta_cap                  - trust region around the natural prediction (+1 forward per active step)
    * steer_*                    - concept steer from two encoded prompts
    * skip_*                     - skip-layer guidance (+1 forward per active step)
    None of these has been validated on real Krea2 images; see the README for what is and is not verified.
    """

    TAG = "Krea2TEnhancerLab"
    KEY = "krea2t_prompt_adherence_enhancer_lab"

    @classmethod
    def INPUT_TYPES(cls):
        t = super().INPUT_TYPES()
        t["optional"] = {**taper_inputs(), **guard_inputs(), **steer_inputs(), **skip_inputs(), **scope_inputs(), **style_inputs()}
        return t

    def apply(self, model, enabled=True, strength=1.0, text_scale=1.0, debug=False,
              late_floor=DEFAULT_LATE_FLOOR, taper_start=DEFAULT_TAPER_START, taper_end=DEFAULT_TAPER_END,
              early_floor=DEFAULT_EARLY_FLOOR, fade_in_end=DEFAULT_FADE_IN_END,
              release_start=DEFAULT_RELEASE_START, release_span=DEFAULT_RELEASE_SPAN, delta_cap=DEFAULT_DELTA_CAP,
              steer_strength=DEFAULT_STEER_STRENGTH, steer_positive=None, steer_negative=None,
              skip_scale=DEFAULT_SKIP_SCALE, skip_layers=DEFAULT_SKIP_LAYERS,
              skip_start=DEFAULT_SKIP_START, skip_end=DEFAULT_SKIP_END,
              partial_pass_scale=DEFAULT_PARTIAL_SCALE, rope_train_grid=DEFAULT_ROPE_GRID,
              style_strength=0.0, style_positive=None, style_negative=None):
        cfg = {
            "enabled": bool(enabled),
            "strength": bounded_float(strength, 1.0, *STRENGTH_RANGE),
            "text_scale": bounded_float(text_scale, 1.0, *TEXT_SCALE_RANGE),
            "debug": bool(debug),
            "_dbg": [0],
            **taper_config(late_floor, taper_start, taper_end, early_floor, fade_in_end),
            "release_start": bounded_float(release_start, DEFAULT_RELEASE_START, 0.0, 1.0),
            "release_span": bounded_float(release_span, DEFAULT_RELEASE_SPAN, 0.02, 1.0),
            "delta_cap": bounded_float(delta_cap, DEFAULT_DELTA_CAP, 0.0, 2.0),
            **steer_config(self.TAG, steer_strength, steer_positive, steer_negative),
            **skip_config(skip_scale, skip_layers, skip_start, skip_end),
            **scope_config(partial_pass_scale, rope_train_grid),
            **style_config(self.TAG, style_strength, style_positive, style_negative),
        }
        patched = attach(model, wrapper_key=self.KEY, config_key=self.KEY, tag=self.TAG, config=cfg)
        if debug:
            shown = {k: v for k, v in cfg.items() if not k.startswith("_")}
            print(f"[{self.TAG}] attached {shown}")
        return (patched,)


class Krea2TEnhancerPro:
    """Everything in Advanced, plus: sampling window, tunable ceiling/clamp,
    custom gain profile, and a per-prompt fusion cache."""

    TAG = "Krea2TEnhancerPro"
    KEY = "krea2t_prompt_adherence_enhancer_pro"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "enabled": ("BOOLEAN", {"default": True}),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                                   "tooltip": "0 = neutral, 1 = full profile, 2 = extrapolated."}),
            "text_scale": ("FLOAT", {"default": 1.0, "min": 0.25, "max": 4.0, "step": 0.05,
                                     "tooltip": "Multiplier on fused text tokens after txtmlp."}),
            "start_percent": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01,
                                        "tooltip": "Enhancer (strength AND text_scale) active from this fraction of the run..."}),
            "end_percent": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                                      "tooltip": "...until this fraction (0 = first step, 1 = last)."}),
            "global_multiplier": ("FLOAT", {"default": DEFAULT_GLOBAL_MULTIPLIER, "min": 1.0, "max": 40.0, "step": 0.5,
                                            "tooltip": "Input gain at strength 1.0 (reference: 15)."}),
            "token_rel_cap": ("FLOAT", {"default": DEFAULT_TOKEN_REL_CAP, "min": 0.05, "max": 4.0, "step": 0.05,
                                        "tooltip": "Max per-token relative change of the fused text (reference: 0.75). "
                                                   "Lower = safer, higher = stronger."}),
            "cache_fusion": ("BOOLEAN", {"default": False,
                                         "tooltip": "Reuse the fusion result across steps for an unchanged prompt "
                                                    "(saves two fusion passes per step). The key does NOT track model "
                                                    "weights: if you change LoRA strengths and re-run the same prompt, "
                                                    "turn this off or restart ComfyUI, or you may get a stale result."}),
            "debug": ("BOOLEAN", {"default": False}),
        }, "optional": {
            "gain_profile": ("STRING", {"default": ",".join(f"{v:g}" for v in DEFAULT_PROFILE_12), "multiline": False,
                                        "tooltip": "12 comma-separated gains at full strength. Blank = reference profile."}),
            "profile_layout": (["original", "per_tap"], {"default": "original",
                                                          "tooltip": "original: reference mapping (profile repeated over 24 chunks). "
                                                                     "per_tap: each tap's two halves share one gain (experimental)."}),
            **taper_inputs(),
        }}

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "apply"
    CATEGORY = CATEGORY

    def apply(self, model, enabled=True, strength=1.0, text_scale=1.0, start_percent=0.0, end_percent=1.0,
              global_multiplier=DEFAULT_GLOBAL_MULTIPLIER, token_rel_cap=DEFAULT_TOKEN_REL_CAP,
              cache_fusion=False, debug=False, gain_profile="", profile_layout="original",
              late_floor=DEFAULT_LATE_FLOOR, taper_start=DEFAULT_TAPER_START, taper_end=DEFAULT_TAPER_END,
              early_floor=DEFAULT_EARLY_FLOOR, fade_in_end=DEFAULT_FADE_IN_END):
        start = bounded_float(start_percent, 0.0, 0.0, 1.0)
        end = bounded_float(end_percent, 1.0, 0.0, 1.0)
        if end < start:
            start, end = end, start
        try:
            profile = parse_profile(gain_profile)
        except ValueError as e:                     # a typo in the profile must not stop the run
            print(f"[{self.TAG}] gain_profile ignored ({e}); using the reference profile.")
            profile = parse_profile("")
        cfg = {
            "enabled": bool(enabled),
            "strength": bounded_float(strength, 1.0, *STRENGTH_RANGE),
            "text_scale": bounded_float(text_scale, 1.0, *TEXT_SCALE_RANGE),
            "start_percent": start,
            "end_percent": end,
            "global_multiplier": bounded_float(global_multiplier, DEFAULT_GLOBAL_MULTIPLIER, 1.0, 40.0),
            "token_rel_cap": bounded_float(token_rel_cap, DEFAULT_TOKEN_REL_CAP, 0.05, 4.0),
            "profile": profile,
            "profile_layout": profile_layout if profile_layout in ("original", "per_tap") else "original",
            "cache_fusion": bool(cache_fusion),
            "debug": bool(debug),
            "_dbg": [0],
            **taper_config(late_floor, taper_start, taper_end, early_floor, fade_in_end),
        }
        patched = attach(model, wrapper_key=self.KEY, config_key=self.KEY, tag=self.TAG, config=cfg)
        if debug:
            shown = {k: v for k, v in cfg.items() if not k.startswith("_")}
            print(f"[{self.TAG}] attached {shown}")
        return (patched,)


GRADE_CHUNK_PIXELS = 24_000_000        # pixels processed per chunk by the grade node


class Krea2NaturalLightGrade:
    """IMAGE -> IMAGE.  Hazy, flat-lit 'candid daylight photo' tone (lifted blacks, bright highlights, flatter shading,
    slightly less saturation, more micro-texture).  Defaults were calibrated on ONE reference pair (see README).
    strength 0 = untouched."""

    TAG = "Krea2NaturalLightGrade"
    D = NATURAL_LIGHT_DEFAULTS

    @classmethod
    def INPUT_TYPES(cls):
        f = lambda key, hi, tip: ("FLOAT", {"default": cls.D[key], "min": 0.0, "max": hi, "step": 0.01, "tooltip": tip})
        return {"required": {
            "image": ("IMAGE",),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "0 = untouched, 1 = full grade."}),
            "black_lift": f("black_lift", 0.4, "Raise the black point (hazy, sun-bleached shadows)."),
            "highlight_gain": f("highlight_gain", 0.6, "Push the brightest areas toward white (hot daylight highlights)."),
            "flatten_light": f("flatten_light", 1.0, "Reduce mid-scale shading contrast (flat, even light instead of cinematic modelling)."),
            "desaturate": f("desaturate", 0.8, "Reduce saturation (natural, unedited colour)."),
            "neutralize_warmth": f("neutralize_warmth", 0.5, "Reduce warm cast (golden tint)."),
            "micro_contrast": f("micro_contrast", 3.0, "Fine-detail contrast for photographic texture (raise for gritty, lower for smooth)."),
            "preserve_exposure": ("BOOLEAN", {"default": True, "tooltip": "Keep each image's median brightness (flatter, not brighter)."}),
            "adapt_to_scene": ("BOOLEAN", {"default": True, "tooltip": "Scale the grade by each image's brightness: night/dim scenes are left alone, "
                                                                        "bright daylight gets the full effect. No per-scene editing needed."}),
        }, "optional": {
            "micro_radius": ("FLOAT", {"default": 2.0, "min": 0.5, "max": 16.0, "step": 0.1,
                                       "tooltip": "Blur radius (pixels of the graded image) used by micro_contrast. 2.0 = the original fixed value, "
                                                  "tuned for ~2K images; use about 1.0 for ~1K images and 3-4 for 4K."}),
        }}

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "apply"
    CATEGORY = "image/krea2"

    def apply(self, image, strength=1.0, black_lift=None, highlight_gain=None, flatten_light=None, desaturate=None,
              neutralize_warmth=None, micro_contrast=None, preserve_exposure=True, adapt_to_scene=True,
              micro_radius=2.0):
        d = self.D
        kw = dict(
            strength=strength,
            black_lift=d["black_lift"] if black_lift is None else black_lift,
            highlight_gain=d["highlight_gain"] if highlight_gain is None else highlight_gain,
            flatten_light=d["flatten_light"] if flatten_light is None else flatten_light,
            desaturate=d["desaturate"] if desaturate is None else desaturate,
            neutralize_warmth=d["neutralize_warmth"] if neutralize_warmth is None else neutralize_warmth,
            micro_contrast=d["micro_contrast"] if micro_contrast is None else micro_contrast,
            preserve_exposure=bool(preserve_exposure), adapt_to_scene=bool(adapt_to_scene), micro_radius=micro_radius)
        if image.ndim != 4 or image.shape[0] == 0:
            return (image,)
        # process in chunks (~24 megapixels at a time) so a long frame batch can never exhaust memory
        chunk = max(1, int(GRADE_CHUNK_PIXELS // max(1, image.shape[1] * image.shape[2])))
        out = torch.cat([natural_light_grade(image[i:i + chunk], **kw) for i in range(0, image.shape[0], chunk)], dim=0)
        return (out,)


NODE_CLASS_MAPPINGS = {
    "Krea2T-Enhancer-Advanced": Krea2TEnhancerAdvanced,
    "Krea2T-Enhancer-Pro": Krea2TEnhancerPro,
    "Krea2T-Enhancer-Lab": Krea2TEnhancerLab,
    "Krea2T-Natural-Light-Grade": Krea2NaturalLightGrade,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "Krea2T-Enhancer-Advanced": "Krea2T Enhancer Advanced",
    "Krea2T-Enhancer-Pro": "Krea2T Enhancer Pro",
    "Krea2T-Enhancer-Lab": "Krea2T Enhancer Lab (experimental)",
    "Krea2T-Natural-Light-Grade": "Krea2T Natural Light Grade",
}
