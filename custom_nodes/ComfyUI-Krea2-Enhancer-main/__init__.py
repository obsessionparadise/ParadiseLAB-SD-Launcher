import importlib

from .attention_weighted_phrase import NODE_CLASS_MAPPINGS as _N1, NODE_DISPLAY_NAME_MAPPINGS as _D1
from .advanced import NODE_CLASS_MAPPINGS as _N2, NODE_DISPLAY_NAME_MAPPINGS as _D2
from .turbo_sigma_scheduler import NODE_CLASS_MAPPINGS as _N3, NODE_DISPLAY_NAME_MAPPINGS as _D3
from .modular import NODE_CLASS_MAPPINGS as _N4, NODE_DISPLAY_NAME_MAPPINGS as _D4

NODE_CLASS_MAPPINGS = {**_N1, **_N2, **_N3, **_N4}
NODE_DISPLAY_NAME_MAPPINGS = {**_D1, **_D2, **_D3, **_D4}

# Added in 1.6.0 (finetuner in 1.7.0).  Each extra module is isolated: if one fails to import (for example `transformers` is missing), the
# enhancer and scheduler nodes above still load.
for _mod in ("phrase_encoder", "lora_selective", "finetuner", "easy"):
    try:
        _m = importlib.import_module(f".{_mod}", __package__ or __name__)
        NODE_CLASS_MAPPINGS.update(_m.NODE_CLASS_MAPPINGS)
        NODE_DISPLAY_NAME_MAPPINGS.update(_m.NODE_DISPLAY_NAME_MAPPINGS)
    except Exception as _e:  # noqa: BLE001
        print(f"[Krea2 Enhancer] optional module '{_mod}' not loaded: {_e}")

# Cosmetic web extension (krea2_easy.js, sitting directly in this folder: no sub-folders anywhere in the pack). It greys out the custom boxes of the Easy node.
# The Python nodes work without it.
WEB_DIRECTORY = "."

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
