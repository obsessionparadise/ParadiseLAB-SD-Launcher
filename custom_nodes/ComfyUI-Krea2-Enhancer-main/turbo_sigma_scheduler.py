"""Krea 2 Turbo reference sigma schedule (Euler, fixed flow shift mu=1.15)."""
from __future__ import annotations

import math

import torch

NODE_NAME = "Krea2TurboReferenceSigmaSchedulerFromLatent"
TURBO_SHIFT = 1.15
VAE_SCALE = 8
DIT_PATCH_SIZE = 2
PIXEL_ALIGNMENT = VAE_SCALE * DIT_PATCH_SIZE  # 16


def latent_resolution(latent) -> tuple[int, int]:
    if not isinstance(latent, dict) or "samples" not in latent:
        raise TypeError("latent must be a ComfyUI LATENT containing 'samples'")
    samples = latent["samples"]
    if not torch.is_tensor(samples) or samples.ndim != 4:
        raise TypeError(f"Krea2 needs a 4D image latent; got shape {getattr(samples, 'shape', None)}")
    h = int(samples.shape[-2]) * VAE_SCALE
    w = int(samples.shape[-1]) * VAE_SCALE
    if w % PIXEL_ALIGNMENT or h % PIXEL_ALIGNMENT:
        raise ValueError(
            f"Krea2 needs width and height divisible by {PIXEL_ALIGNMENT}; this latent is {w}x{h}. "
            "Change the Empty Latent dimensions."
        )
    return w, h


_WARNED = {"class": False}


def validate_turbo_model(model) -> None:
    name = type(model.model).__name__
    if name != "Krea2" and not _WARNED["class"]:
        # A renamed class in a future ComfyUI must not block the queue: the shift check below is what really matters.
        _WARNED["class"] = True
        print(f"[Krea2 Turbo Sigmas] NOTE: the MODEL class is '{name}', not 'Krea2'. Continuing because only the timestep shift matters here.")
    try:
        shift = float(model.get_model_object("model_sampling").shift)
    except Exception as e:
        raise TypeError("This scheduler needs a Krea 2 Turbo MODEL whose model_sampling exposes a `shift` "
                        f"(got {name}: {e}).") from e
    if not math.isclose(shift, TURBO_SHIFT, rel_tol=0.0, abs_tol=1e-7):
        raise ValueError(
            f"Krea 2 Turbo uses a fixed timestep shift of {TURBO_SHIFT}; the connected MODEL has {shift}. "
            "Remove the conflicting model-sampling shift node."
        )


def turbo_sigmas(steps: int, denoise: float) -> torch.Tensor:
    """steps+1 sigmas, descending 1 -> 0.  denoise<1 keeps the tail of a longer schedule."""
    if denoise <= 0.0:
        return torch.empty(0, dtype=torch.float32)
    total = steps if denoise >= 1.0 else int(steps / denoise)
    t = torch.linspace(1.0, 0.0, total + 1, dtype=torch.float64)
    e = math.exp(TURBO_SHIFT)
    sig = (e * t) / (1.0 + (e - 1.0) * t)
    return sig[-(steps + 1):].to(torch.float32)


class Krea2TurboReferenceSigmaSchedulerFromLatent:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "latent": ("LATENT", {"tooltip": "The same Empty Latent used by the sampler; validated and passed through."}),
                "steps": ("INT", {"default": 8, "min": 1, "max": 10000, "tooltip": "Reference Turbo setup uses 8 steps."}),
                "denoise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                                      "tooltip": "1.0 = full schedule; lower keeps the last `steps` steps of a longer one."}),
            }
        }

    RETURN_TYPES = ("SIGMAS", "LATENT")
    RETURN_NAMES = ("sigmas", "latent")
    FUNCTION = "get_sigmas"
    CATEGORY = "model/sampling/schedulers"
    DESCRIPTION = (
        "Euler sigma schedule for Krea 2 Turbo (fixed shift mu=1.15). Validates the latent is on the "
        "16-pixel grid and passes it through unchanged."
    )

    def get_sigmas(self, model, latent, steps, denoise):
        validate_turbo_model(model)
        latent_resolution(latent)
        return turbo_sigmas(int(steps), float(denoise)), latent


NODE_CLASS_MAPPINGS = {NODE_NAME: Krea2TurboReferenceSigmaSchedulerFromLatent}
NODE_DISPLAY_NAME_MAPPINGS = {NODE_NAME: "Krea2 Turbo Reference Sigmas (From Latent)"}
