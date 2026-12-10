"""Base enhancer node (MODEL -> MODEL).  Node ID and widget order match the
original pack so existing workflows load unchanged: ComfyUI-Krea2T-Enhancer.

The late-step taper widgets are appended as *optional* inputs, so workflows saved
before this version still load (the new widgets take their defaults)."""
from __future__ import annotations

from ._attention_weighting_layout import (
    DEFAULT_EARLY_FLOOR,
    DEFAULT_FADE_IN_END,
    DEFAULT_LATE_FLOOR,
    LEGACY_LATE_FLOOR,
    DEFAULT_TAPER_END,
    DEFAULT_TAPER_START,
    STRENGTH_RANGE,
    attach,
    bounded_float,
    taper_inputs,
)

CATEGORY = "conditioning/krea2"


def taper_config(late_floor, taper_start, taper_end,
                 early_floor=DEFAULT_EARLY_FLOOR, fade_in_end=DEFAULT_FADE_IN_END,
                 late_floor_fallback=DEFAULT_LATE_FLOOR) -> dict:
    return {
        "late_floor": bounded_float(late_floor, late_floor_fallback, 0.0, 1.0),
        "taper_start": bounded_float(taper_start, DEFAULT_TAPER_START, 0.0, 1.0),
        "taper_end": bounded_float(taper_end, DEFAULT_TAPER_END, 0.0, 1.0),
        "early_floor": bounded_float(early_floor, DEFAULT_EARLY_FLOOR, 0.0, 1.0),
        "fade_in_end": bounded_float(fade_in_end, DEFAULT_FADE_IN_END, 0.0, 1.0),
    }


class ComfyUIKrea2TEnhancer:
    """MODEL -> MODEL.  strength 0 = neutral, 1 = full, up to 2.

    Same node ID and widgets as the original pack, and (since 1.6.1) the same DEFAULT behaviour: no late-step fade
    (late_floor 1.0).  Set late_floor below 1.0 to opt in to the fade."""

    TAG = "Krea2TEnhancer"
    KEY = "krea2t_prompt_adherence_enhancer"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "enabled": ("BOOLEAN", {"default": True}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "debug": ("BOOLEAN", {"default": False}),
            },
            "optional": taper_inputs(LEGACY_LATE_FLOOR),
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "apply"
    CATEGORY = CATEGORY

    def apply(self, model, enabled=True, strength=1.0, debug=False,
              late_floor=LEGACY_LATE_FLOOR, taper_start=DEFAULT_TAPER_START, taper_end=DEFAULT_TAPER_END,
              early_floor=DEFAULT_EARLY_FLOOR, fade_in_end=DEFAULT_FADE_IN_END):
        cfg = {
            "enabled": bool(enabled),
            "strength": bounded_float(strength, 1.0, *STRENGTH_RANGE),
            "text_scale": 1.0,
            "debug": bool(debug),
            "_dbg": [0],
            **taper_config(late_floor, taper_start, taper_end, early_floor, fade_in_end, LEGACY_LATE_FLOOR),
        }
        patched = attach(model, wrapper_key=self.KEY, config_key=self.KEY, tag=self.TAG, config=cfg)
        if debug:
            print(f"[{self.TAG}] attached enabled={enabled} strength={cfg['strength']:.3f} "
                  f"late_floor={cfg['late_floor']:.2f} taper={cfg['taper_start']:.2f}-{cfg['taper_end']:.2f}")
        return (patched,)


NODE_CLASS_MAPPINGS = {"ComfyUI-Krea2T-Enhancer": ComfyUIKrea2TEnhancer}
NODE_DISPLAY_NAME_MAPPINGS = {"ComfyUI-Krea2T-Enhancer": "ComfyUI-Krea2T-Enhancer"}
