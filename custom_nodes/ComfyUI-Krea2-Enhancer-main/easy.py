"""Krea2T Enhancer (Easy): the Lab enhancer with point-and-click presets instead of typing numbers.

`strength` and `text_scale` are dropdowns of ready-made values (strength 0.05 ... 2.0, text scale 0.5 ... 4.0).  Pick `custom` in a dropdown and the
matching `custom_...` box is used instead, so any value can be typed; with a preset selected the box is ignored (and greyed out by the web extension).
Everything else is exactly the Lab node: fade, depth release, trust region, steers, skip-layer, scope guard.
"""
import math

from .advanced import Krea2TEnhancerLab

CUSTOM = "custom"
STRENGTH_PRESETS = ["0.05", "0.1", "0.25", "0.5", "0.75", "1.0", "1.25", "1.5", "2.0"]
TEXT_SCALE_PRESETS = ["0.5", "0.75", "1.0", "1.25", "1.5", "1.6", "1.75", "1.8", "2.0", "2.5", "3.0", "4.0"]


def resolve_quick(choice, custom, fallback):
    """Dropdown choice + custom box -> the number to use.  A preset wins; `custom` (or anything unreadable) uses the box."""
    def num(v):
        try:
            f = float(v)
        except (TypeError, ValueError):
            return None
        return f if math.isfinite(f) else None

    if isinstance(choice, bool):
        choice = CUSTOM
    if isinstance(choice, (int, float)):
        picked = num(choice)
    elif isinstance(choice, str) and choice.strip().lower() != CUSTOM:
        picked = num(choice)
    else:
        picked = None
    if picked is not None:
        return picked
    boxed = num(custom)
    return boxed if boxed is not None else float(fallback)


class Krea2TEnhancerEasy(Krea2TEnhancerLab):
    """Lab enhancer with preset switches for strength and text scale plus a custom value."""

    TAG = "Krea2TEnhancerEasy"
    KEY = "krea2t_prompt_adherence_enhancer_easy"

    @classmethod
    def INPUT_TYPES(cls):
        base = super().INPUT_TYPES()
        required = {
            "model": ("MODEL",),
            "enabled": base["required"]["enabled"],
            "strength": ([*STRENGTH_PRESETS, CUSTOM], {
                "default": "0.1",
                "tooltip": "Pick a ready-made strength (0 = neutral, 1 = full profile, 2 = extrapolated). Pick 'custom' to use custom_strength instead."}),
            "custom_strength": ("FLOAT", {
                "default": 0.1, "min": 0.0, "max": 2.0, "step": 0.01,
                "tooltip": "Used ONLY when strength = custom. With a preset selected this box just shows the preset and is greyed out."}),
            "text_scale": ([*TEXT_SCALE_PRESETS, CUSTOM], {
                "default": "1.0",
                "tooltip": "Pick a ready-made text scale (1.0 = off; the original pack suggests 1.5-2.0 for adherence). Pick 'custom' to use custom_text_scale instead."}),
            "custom_text_scale": ("FLOAT", {
                "default": 1.0, "min": 0.25, "max": 4.0, "step": 0.01,
                "tooltip": "Used ONLY when text_scale = custom. With a preset selected this box just shows the preset and is greyed out."}),
            "debug": base["required"]["debug"],
        }
        return {"required": required, "optional": base["optional"]}

    def apply(self, model, enabled=True, strength="0.1", custom_strength=0.1, text_scale="1.0", custom_text_scale=1.0,
              debug=False, **kwargs):
        s = resolve_quick(strength, custom_strength, 0.1)
        t = resolve_quick(text_scale, custom_text_scale, 1.0)
        if debug:
            print(f"[{self.TAG}] strength {strength!r} -> {s}, text_scale {text_scale!r} -> {t}")
        return super().apply(model, enabled=enabled, strength=s, text_scale=t, debug=debug, **kwargs)


NODE_CLASS_MAPPINGS = {"Krea2T-Enhancer-Easy": Krea2TEnhancerEasy}
NODE_DISPLAY_NAME_MAPPINGS = {"Krea2T-Enhancer-Easy": "Krea2T Enhancer (Easy: presets + custom)"}
