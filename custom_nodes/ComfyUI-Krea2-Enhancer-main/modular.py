"""Modular enhancer nodes (v1.4).

The Lab node bundled everything into one 20-widget node.  This file splits it into small MODEL -> MODEL nodes that
you can use alone, together, in any order, and bypass individually (Ctrl+B) or as a group:

    Core        Krea2T Strength        strength (+ token cap / input gain)      -> works ALONE
                Krea2T Text Scale      text_scale                               -> works ALONE
                (use both together by chaining them, or either one by itself)
    Lab pack    Krea2T Fade            late_floor, taper_start, taper_end, early_floor, fade_in_end
                Krea2T Depth Release + Trust Region    release_start, release_span, delta_cap
                Krea2T Scope Guard     partial_pass_scale, rope_train_grid
                Krea2T Skip-Layer Guidance             skip_scale, skip_layers, skip_start, skip_end
                Krea2T Concept Steer   steer_strength + positive / negative concept
                Krea2T Style Steer     style_strength + positive / negative look

How they cooperate: every node clones the incoming MODEL and writes ONLY its own settings into ONE shared config
(`MOD_KEY`), then re-registers the single enhancer wrapper.  The wrapper is exactly the one the Lab node uses (same math,
same guards, same fail-safe), so there is never more than one wrapper to fight over the "already active" guard.
Consequences:
  * order does not matter, and a node that is bypassed simply leaves its settings out;
  * Strength alone  -> text_scale stays 1.0;   Text Scale alone -> strength stays 0.0;
  * nodes that are not in the chain keep the pack defaults (so the default late-step fade applies unless a Fade node
    changes it; put late_floor = 1.0 in a Fade node to switch the fade off).
Do not mix these nodes with the older Advanced / Pro / Lab nodes on the same MODEL: each family has its own wrapper and
the outer one wins.
"""
from __future__ import annotations

from ._attention_weighting_layout import (
    DEFAULT_DELTA_CAP,
    DEFAULT_EARLY_FLOOR,
    DEFAULT_FADE_IN_END,
    DEFAULT_GLOBAL_MULTIPLIER,
    DEFAULT_LATE_FLOOR,
    DEFAULT_PARTIAL_SCALE,
    DEFAULT_RELEASE_SPAN,
    DEFAULT_RELEASE_START,
    DEFAULT_ROPE_GRID,
    DEFAULT_SKIP_END,
    DEFAULT_SKIP_LAYERS,
    DEFAULT_SKIP_SCALE,
    DEFAULT_SKIP_START,
    DEFAULT_TAPER_END,
    DEFAULT_TAPER_START,
    DEFAULT_TOKEN_REL_CAP,
    STRENGTH_RANGE,
    TEXT_SCALE_RANGE,
    attach,
    bounded_float,
    parse_profile,
    scope_config,
    skip_config,
    steer_config,
    style_config,
)
from .attention_weighted_phrase import CATEGORY, taper_config

MOD_KEY = "krea2t_modular_enhancer"      # one shared config + one wrapper for the whole family
MOD_TAG = "Krea2T"

# Recommended starting values for a fresh node (the reference node ships strength 1.0 = full profile, which is a lot).
START_STRENGTH = 0.15
START_TEXT_SCALE = 1.2


def attach_modular(model, updates: dict, debug: bool = False):
    """Clone `model`, merge `updates` into the shared enhancer config and (re-)register the single wrapper.

    Settings written by earlier nodes in the chain are kept; this node only overwrites the keys it owns.
    """
    prev = None
    try:
        prev = model.model_options.get("transformer_options", {}).get(MOD_KEY)
    except Exception:
        prev = None
    cfg = dict(prev) if isinstance(prev, dict) else {"enabled": True, "strength": 0.0, "text_scale": 1.0, "debug": False}
    cfg.pop("_sigma_table", None)                 # rebuilt by attach() from the CURRENT model (a shift node may sit in between)
    cfg["_dbg"] = [0]                             # fresh debug counter per run
    cfg["debug"] = bool(cfg.get("debug")) or bool(debug)
    cfg.update(updates)
    patched = attach(model, wrapper_key=MOD_KEY, config_key=MOD_KEY, tag=MOD_TAG, config=cfg)
    if debug:
        shown = {k: v for k, v in cfg.items() if not k.startswith("_")}
        print(f"[{MOD_TAG}] chain config now {shown}")
    return patched


class _ModularBase:
    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "apply"
    CATEGORY = CATEGORY


# --------------------------------------------------------------------------- #
# Core: strength and text_scale, independent
# --------------------------------------------------------------------------- #
class Krea2TStrength(_ModularBase):
    """Prompt-adherence boost of the text fusion ('strength').  Works alone; text_scale is NOT touched."""
    DESCRIPTION = ("Strength of the text-fusion boost only. Use alone, or chain with 'Krea2T Text Scale' to use both. "
                   "0 = neutral, 1 = full reference profile, up to 2 = extrapolated.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "strength": ("FLOAT", {"default": START_STRENGTH, "min": STRENGTH_RANGE[0], "max": STRENGTH_RANGE[1], "step": 0.01,
                                   "tooltip": "0 = neutral, 1 = full reference profile, 2 = extrapolated. Start low (0.1-0.2)."}),
            "token_rel_cap": ("FLOAT", {"default": DEFAULT_TOKEN_REL_CAP, "min": 0.05, "max": 4.0, "step": 0.05,
                                        "tooltip": "Hard limit on how far any text token may move from its natural value "
                                                   "(relative change). Lower = safer (fewer extra items / artifacts), higher = stronger. "
                                                   "Reference: 0.75."}),
            "global_multiplier": ("FLOAT", {"default": DEFAULT_GLOBAL_MULTIPLIER, "min": 1.0, "max": 40.0, "step": 0.5,
                                            "tooltip": "Input gain at strength 1.0 (reference: 15)."}),
            "debug": ("BOOLEAN", {"default": False}),
        }, "optional": {
            "profile_layout": (["original", "per_tap"], {"default": "original",
                                                          "tooltip": "original: reference mapping (12-value profile repeated over 24 half-width chunks). "
                                                                     "per_tap: each tap's two halves share one gain (experimental). "
                                                                     "Default = previous behaviour."}),
            "gain_profile": ("STRING", {"default": "", "multiline": False,
                                        "tooltip": "12 comma-separated gains at full strength. Blank = reference profile (previous behaviour)."}),
        }}

    def apply(self, model, strength=START_STRENGTH, token_rel_cap=DEFAULT_TOKEN_REL_CAP,
              global_multiplier=DEFAULT_GLOBAL_MULTIPLIER, debug=False, profile_layout="original", gain_profile=""):
        try:
            profile = parse_profile(gain_profile)
        except Exception as e:                      # a typo in the profile must not stop the run
            print(f"[{MOD_TAG}] gain_profile ignored ({e}); using the reference profile.")
            profile = parse_profile("")
        upd = {
            "strength": bounded_float(strength, START_STRENGTH, *STRENGTH_RANGE),
            "token_rel_cap": bounded_float(token_rel_cap, DEFAULT_TOKEN_REL_CAP, 0.05, 4.0),
            "global_multiplier": bounded_float(global_multiplier, DEFAULT_GLOBAL_MULTIPLIER, 1.0, 40.0),
            "profile": profile,
            "profile_layout": profile_layout if profile_layout in ("original", "per_tap") else "original",
        }
        return (attach_modular(model, upd, debug),)


class Krea2TTextScale(_ModularBase):
    """Scale of the fused text tokens ('text_scale').  Works alone; strength is NOT touched."""
    DESCRIPTION = ("Text scale only (multiplier on the fused text tokens after txtmlp). Use alone, or chain with "
                   "'Krea2T Strength' to use both. 1.0 = neutral.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "text_scale": ("FLOAT", {"default": START_TEXT_SCALE, "min": TEXT_SCALE_RANGE[0], "max": TEXT_SCALE_RANGE[1], "step": 0.01,
                                     "tooltip": "Multiplier on fused text tokens. 1.0 = neutral. Values far above ~1.3 tend to "
                                                "over-condition (extra items, artifacts); the Fade node limits it to the early steps."}),
            "debug": ("BOOLEAN", {"default": False}),
        }}

    def apply(self, model, text_scale=START_TEXT_SCALE, debug=False):
        return (attach_modular(model, {"text_scale": bounded_float(text_scale, START_TEXT_SCALE, *TEXT_SCALE_RANGE)}, debug),)


# --------------------------------------------------------------------------- #
# Lab pack: everything that used to sit between `late_floor` and `style_strength`
# --------------------------------------------------------------------------- #
class Krea2TFade(_ModularBase):
    """Step envelope for strength, text_scale and both steers: fade-in at the start, fade-out at the end."""
    DESCRIPTION = "late_floor / taper_start / taper_end / early_floor / fade_in_end. late_floor = 1.0 switches the fade off."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "late_floor": ("FLOAT", {"default": DEFAULT_LATE_FLOOR, "min": 0.0, "max": 1.0, "step": 0.05,
                                     "tooltip": "Fraction of the effect still applied in the final steps. 0 = fades out completely "
                                                "(protects fingers/toes/nails). 1 = no fade-out."}),
            "taper_start": ("FLOAT", {"default": DEFAULT_TAPER_START, "min": 0.0, "max": 1.0, "step": 0.01,
                                      "tooltip": "Fraction of the run where the fade-out begins."}),
            "taper_end": ("FLOAT", {"default": DEFAULT_TAPER_END, "min": 0.0, "max": 1.0, "step": 0.01,
                                    "tooltip": "Fraction of the run where the fade-out reaches late_floor."}),
            "early_floor": ("FLOAT", {"default": DEFAULT_EARLY_FLOOR, "min": 0.0, "max": 1.0, "step": 0.05,
                                      "tooltip": "Fraction of the effect on the FIRST step. 1 = no fade-in."}),
            "fade_in_end": ("FLOAT", {"default": DEFAULT_FADE_IN_END, "min": 0.0, "max": 1.0, "step": 0.01,
                                      "tooltip": "Fraction of the run where the fade-in reaches full effect (0 = off)."}),
        }}

    def apply(self, model, late_floor=DEFAULT_LATE_FLOOR, taper_start=DEFAULT_TAPER_START, taper_end=DEFAULT_TAPER_END,
              early_floor=DEFAULT_EARLY_FLOOR, fade_in_end=DEFAULT_FADE_IN_END):
        return (attach_modular(model, taper_config(late_floor, taper_start, taper_end, early_floor, fade_in_end)),)


class Krea2TReleaseTrust(_ModularBase):
    """EXPERIMENTAL: depth release of the enlarged text stream + trust region around the natural prediction."""
    DESCRIPTION = ("release_start / release_span (text stream shrinks back to normal size mid-network; needs Text Scale != 1) and "
                   "delta_cap (trust region, +1 forward pass per active step). Both are off at their defaults.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "release_start": ("FLOAT", {"default": DEFAULT_RELEASE_START, "min": 0.0, "max": 1.0, "step": 0.01,
                                        "tooltip": "EXPERIMENTAL: fraction of depth where the enlarged text stream starts shrinking back. "
                                                   "1.0 = off. No effect while NAG is active or the model is torch.compile'd."}),
            "release_span": ("FLOAT", {"default": DEFAULT_RELEASE_SPAN, "min": 0.02, "max": 1.0, "step": 0.01,
                                       "tooltip": "Fraction of depth over which the release happens."}),
            "delta_cap": ("FLOAT", {"default": DEFAULT_DELTA_CAP, "min": 0.0, "max": 2.0, "step": 0.05,
                                    "tooltip": "Trust region: max correction per location as a multiple of the natural prediction. "
                                               "0 = off. >0 costs one extra forward pass on active steps. Try 0.3-0.5."}),
        }}

    def apply(self, model, release_start=DEFAULT_RELEASE_START, release_span=DEFAULT_RELEASE_SPAN, delta_cap=DEFAULT_DELTA_CAP):
        return (attach_modular(model, {
            "release_start": bounded_float(release_start, DEFAULT_RELEASE_START, 0.0, 1.0),
            "release_span": bounded_float(release_span, DEFAULT_RELEASE_SPAN, 0.02, 1.0),
            "delta_cap": bounded_float(delta_cap, DEFAULT_DELTA_CAP, 0.0, 2.0),
        }),)


class Krea2TScopeGuard(_ModularBase):
    """Where the enhancer applies: protects refine / detailer passes, optional RoPE position fit."""
    DESCRIPTION = ("partial_pass_scale scales the whole enhancer in partial-denoise passes (refine, detailer, img2img); "
                   "rope_train_grid compresses positions on oversized canvases (EXPERIMENTAL, 0 = off).")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "partial_pass_scale": ("FLOAT", {"default": DEFAULT_PARTIAL_SCALE, "min": 0.0, "max": 1.0, "step": 0.05,
                                             "tooltip": "Multiplier on the whole enhancer in PARTIAL-denoise passes. 0 = those passes see the plain "
                                                        "model (recommended against repeated background items). 1 = no change. The base pass is never affected."}),
            "rope_train_grid": ("INT", {"default": DEFAULT_ROPE_GRID, "min": 0, "max": 512, "step": 1,
                                        "tooltip": "EXPERIMENTAL: if the image grid (pixels/16 per side) exceeds this, positions are compressed to fit. "
                                                   "0 = off. 128 = the 2048 px limit. May soften fine detail."}),
        }}

    def apply(self, model, partial_pass_scale=DEFAULT_PARTIAL_SCALE, rope_train_grid=DEFAULT_ROPE_GRID):
        return (attach_modular(model, scope_config(partial_pass_scale, rope_train_grid)),)


class Krea2TSkipLayer(_ModularBase):
    """EXPERIMENTAL skip-layer guidance (+1 forward pass per active step)."""
    DESCRIPTION = "v + skip_scale * (v - v_with_layers_skipped) inside [skip_start, skip_end]. skip_scale 0 = off."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "skip_scale": ("FLOAT", {"default": DEFAULT_SKIP_SCALE, "min": 0.0, "max": 10.0, "step": 0.1,
                                     "tooltip": "Guidance strength. 0 = off. Costs one extra forward pass on the steps inside the window. Try 1-3."}),
            "skip_layers": ("STRING", {"default": DEFAULT_SKIP_LAYERS, "multiline": False,
                                       "tooltip": "Comma-separated block indices to skip (Krea2 has 28: 0-27). 2-3 layers work best; sweep them."}),
            "skip_start": ("FLOAT", {"default": DEFAULT_SKIP_START, "min": 0.0, "max": 1.0, "step": 0.01,
                                     "tooltip": "Skip guidance active from this fraction of the run..."}),
            "skip_end": ("FLOAT", {"default": DEFAULT_SKIP_END, "min": 0.0, "max": 1.0, "step": 0.01,
                                   "tooltip": "...until this fraction. Structure forms early, so keep it in the first third."}),
        }}

    def apply(self, model, skip_scale=DEFAULT_SKIP_SCALE, skip_layers=DEFAULT_SKIP_LAYERS,
              skip_start=DEFAULT_SKIP_START, skip_end=DEFAULT_SKIP_END):
        return (attach_modular(model, skip_config(skip_scale, skip_layers, skip_start, skip_end)),)


class Krea2TConceptSteer(_ModularBase):
    """Concept steer (e.g. body type): shifts text tokens toward (positive - negative)."""
    DESCRIPTION = ("steer_strength 1.0 = 10% of each token's size toward (positive - negative). Encode two scene-neutral "
                   "concept prompts with the same CLIP. A nudge, not a trained control.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "steer_positive": ("CONDITIONING", {"tooltip": "Encode the concept you WANT."}),
            "steer_negative": ("CONDITIONING", {"tooltip": "Encode the opposite concept."}),
            "steer_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3.0, "step": 0.05,
                                         "tooltip": "1.0 shifts each token's taps by 10% of their own size. 0 = off. Follows the Fade envelope."}),
        }}

    def apply(self, model, steer_positive, steer_negative, steer_strength=1.0):
        return (attach_modular(model, steer_config(MOD_TAG + "/concept", steer_strength, steer_positive, steer_negative)),)


class Krea2TStyleSteer(_ModularBase):
    """Style steer (the photographic look): a second, independent concept steer."""
    DESCRIPTION = ("style_strength shifts text tokens toward (positive look - negative look). Keep both prompts scene-neutral, and "
                   "avoid words that mean desaturation ('neutral colors', 'flat exposure', 'muted'): they fade colors.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "style_positive": ("CONDITIONING", {"tooltip": "Encode the look you WANT."}),
            "style_negative": ("CONDITIONING", {"tooltip": "Encode the look you want to AVOID."}),
            "style_strength": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 3.0, "step": 0.05,
                                         "tooltip": "0 = off. Same mechanism and fade as Concept Steer. Start at 0.3-0.5."}),
        }}

    def apply(self, model, style_positive, style_negative, style_strength=0.5):
        return (attach_modular(model, style_config(MOD_TAG, style_strength, style_positive, style_negative)),)


NODE_CLASS_MAPPINGS = {
    "Krea2T-Strength": Krea2TStrength,
    "Krea2T-TextScale": Krea2TTextScale,
    "Krea2T-Fade": Krea2TFade,
    "Krea2T-ReleaseTrust": Krea2TReleaseTrust,
    "Krea2T-ScopeGuard": Krea2TScopeGuard,
    "Krea2T-SkipLayer": Krea2TSkipLayer,
    "Krea2T-ConceptSteer": Krea2TConceptSteer,
    "Krea2T-StyleSteer": Krea2TStyleSteer,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "Krea2T-Strength": "Krea2T Strength",
    "Krea2T-TextScale": "Krea2T Text Scale",
    "Krea2T-Fade": "Krea2T Fade (Lab pack)",
    "Krea2T-ReleaseTrust": "Krea2T Depth Release + Trust Region (Lab pack)",
    "Krea2T-ScopeGuard": "Krea2T Scope Guard (Lab pack)",
    "Krea2T-SkipLayer": "Krea2T Skip-Layer Guidance (Lab pack)",
    "Krea2T-ConceptSteer": "Krea2T Concept Steer (Lab pack)",
    "Krea2T-StyleSteer": "Krea2T Style Steer (Lab pack)",
}
