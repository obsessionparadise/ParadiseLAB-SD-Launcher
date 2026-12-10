"""Model-only LoRA loaders that keep or drop Krea2's text-conditioning branches.

Built from the published description of capitan01R's "Selective LoRA Loader" and "LoRA Isolation" nodes in
ComfyUI-Krea2T-Enhancer (MIT); this is a fresh implementation, not a copy.  It filters the LoRA file by tensor
name and then hands the remaining tensors to ComfyUI's normal model-only LoRA loading.  Input names may differ
from the original nodes, so workflows saved with those nodes will not map onto these automatically.

Branches (matched on the tensor name, with '.', '_' and '/' treated alike):
  projection : txtfusion.projector
  textfusion : the rest of txtfusion (layerwise / refiner blocks)
  txtmlp     : the external txtmlp
  other      : everything else (attention / MLP of the shared blocks, ...) - always kept
"""
import re

BUCKETS = ("projection", "textfusion", "txtmlp", "other")


def _norm(key):
    return re.sub(r"[^a-z0-9]+", "_", str(key).lower())


def classify_key(key):
    name = _norm(key)
    if "txtfusion_projector" in name:
        return "projection"
    if "txtfusion" in name:
        return "textfusion"
    if "txtmlp" in name:
        return "txtmlp"
    return "other"


def filter_lora(lora, drop):
    """Return (kept_dict, found_counts, kept_counts).  `drop` is a set of bucket names to remove."""
    found = {b: 0 for b in BUCKETS}
    kept_counts = {b: 0 for b in BUCKETS}
    kept = {}
    for key, value in lora.items():
        bucket = classify_key(key)
        found[bucket] += 1
        if bucket in drop:
            continue
        kept[key] = value
        kept_counts[bucket] += 1
    return kept, found, kept_counts


def _format_report(lora_name, strength, found, kept, note):
    lines = [f"lora: {lora_name}", f"strength_model: {strength}", note]
    for b in BUCKETS:
        lines.append(f"{b:<10} found {found[b]:>4}  kept {kept[b]:>4}")
    return "\n".join(lines)


def apply_filtered_lora(model, lora_name, strength, drop, keep_only=None):
    """Load `lora_name`, drop the given branches (or keep only `keep_only` branches) and patch `model`."""
    import comfy.sd
    import comfy.utils
    import folder_paths

    if lora_name in (None, "", "None"):
        return model, "no LoRA selected - model passed through unchanged"
    path = folder_paths.get_full_path_or_raise("loras", lora_name)
    lora = comfy.utils.load_torch_file(path, safe_load=True)
    if keep_only is not None:
        drop = set(BUCKETS) - set(keep_only)
    kept, found, kept_counts = filter_lora(lora, set(drop))
    try:
        strength = float(strength)
    except Exception:
        strength = 1.0
    if strength == 0.0 or not kept:
        note = "strength is 0" if strength == 0.0 else "nothing left after filtering"
        return model, _format_report(lora_name, strength, found, kept_counts, f"{note} - model passed through unchanged")
    patched, _ = comfy.sd.load_lora_for_models(model, None, kept, strength, 0)
    return patched, _format_report(lora_name, strength, found, kept_counts, "applied through ComfyUI's model-only LoRA loading")


def _lora_names():
    import folder_paths

    return folder_paths.get_filename_list("loras")


class Krea2SelectiveLoraLoaderModelOnlyProjection:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "lora_name": (_lora_names(),),
                "strength_model": ("FLOAT", {"default": 1.0, "min": -100.0, "max": 100.0, "step": 0.01}),
                "load_projection": ("BOOLEAN", {"default": True, "tooltip": "Keep the txtfusion.projector updates."}),
                "load_textfusion": ("BOOLEAN", {"default": True, "tooltip": "Keep the remaining txtfusion layers (layerwise / refiner blocks)."}),
                "load_txtmlp": ("BOOLEAN", {"default": True, "tooltip": "Keep the external txtmlp updates."}),
            }
        }

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "report")
    FUNCTION = "load"
    CATEGORY = "Krea2/lora"
    DESCRIPTION = ("Model-only LoRA loader with switches for the Krea2 projector, the remaining TextFusion path and the external "
                   "text MLP. Every other tensor in the LoRA stays eligible.")

    def load(self, model, lora_name, strength_model, load_projection, load_textfusion, load_txtmlp):
        drop = set()
        if not load_projection:
            drop.add("projection")
        if not load_textfusion:
            drop.add("textfusion")
        if not load_txtmlp:
            drop.add("txtmlp")
        return apply_filtered_lora(model, lora_name, strength_model, drop)


class Krea2TextPathDeltaIsolation:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "lora_name": (_lora_names(),),
                "strength_model": ("FLOAT", {"default": 1.0, "min": -100.0, "max": 100.0, "step": 0.01}),
                "apply_projector": ("BOOLEAN", {"default": True}),
                "apply_txtmlp": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "report")
    FUNCTION = "load"
    CATEGORY = "Krea2/lora"
    DESCRIPTION = "Testing utility: applies ONLY the saved projector and external text-MLP updates of a LoRA; everything else is dropped."

    def load(self, model, lora_name, strength_model, apply_projector, apply_txtmlp):
        keep = set()
        if apply_projector:
            keep.add("projection")
        if apply_txtmlp:
            keep.add("txtmlp")
        return apply_filtered_lora(model, lora_name, strength_model, set(), keep_only=keep)


NODE_CLASS_MAPPINGS = {
    "Krea2SelectiveLoraLoaderModelOnlyProjection": Krea2SelectiveLoraLoaderModelOnlyProjection,
    "Krea2TextPathDeltaIsolation": Krea2TextPathDeltaIsolation,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "Krea2SelectiveLoraLoaderModelOnlyProjection": "Krea2 Selective LoRA Loader Model Only (Projection Split)",
    "Krea2TextPathDeltaIsolation": "Krea2 · Projector + External MLP · LoRA Isolation",
}
