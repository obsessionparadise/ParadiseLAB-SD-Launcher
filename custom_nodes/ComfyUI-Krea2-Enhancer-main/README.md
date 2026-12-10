# ComfyUI-Krea2-Enhancer

Prompt-adherence enhancer nodes and a Turbo sigma scheduler for **Krea 2** in ComfyUI, plus (1.6) attention-weighted phrases and selective LoRA loaders.
Node IDs and widget order of the original nodes are unchanged, so existing workflows load, and (1.6.1) the two nodes that share the original pack's IDs
also default to the original behaviour (no late-step fade).

## Install
Copy this folder to `ComfyUI/custom_nodes/ComfyUI-Krea2-Enhancer-main` and restart. No extra packages (the phrase node uses `transformers` and ComfyUI's
`comfy/text_encoders/qwen25_tokenizer`, both part of a normal ComfyUI install). Keep **only one** enhancer pack: this one and the original
`ComfyUI-Krea2T-Enhancer` (capitan01R; deleted upstream in Oct 2026, community mirrors exist) register the same node IDs and conflict, and which one wins depends on load order.

## Read this first: what is and is not proven
| Claim | Status |
|---|---|
| The patches hit the right places in ComfyUI's real Krea2 code; neutral settings change nothing; patches are always removed | **Verified by the author** with test suites that are **not included** in this archive (see the note below). `test_pack_logic.py` re-checks the wrapper's patch/restore/fail-safe behaviour with stand-ins. |
| NaN/overflow never reaches the sampler (fusion guard, fp16 headroom, step re-run) | **Verified on the code paths**, not provoked on a real fp16 GPU |
| Step positions delivered by the real sampler / partial-denoise passes | **Verified** against ComfyUI's real sampler and `ModelSamplingFlux` |
| The late-step fade, depth release, trust region, concept steer, skip-layer guidance reduce deformities or change body type on real images | **UNVERIFIED hypotheses.** No real Krea 2 weights or GPU were available. Defaults are heuristics, not tuned. |

Change one setting per run on a fixed seed to find out what actually helps on your model.

> **About the test suites and tools named below.** `test_pack_logic.py` (added in 1.5.0, needs no ComfyUI or GPU) is the only test shipped in this archive.
> The heavier suites (`test_real_krea2.py`, `test_comfy_e2e.py`, `test_fuzz_*.py`, `test_live_server.py`) and the `tools/` scripts (`ablation_sweep.py`, `calibrate_grade.py`,
> `validate_workflow.py`) are described here as they were run by the author but are **not included**, so the "Verified" rows cannot be re-run from this archive.

## Modular nodes (1.4) - use strength, text scale and the Lab features separately or together
The Lab node (20 widgets) is split into small `MODEL -> MODEL` nodes (category `conditioning/krea2`). Use any of them alone, chain any
subset in any order, and bypass each one (Ctrl+B) or a whole group of them at any time.

| Node | Widgets | Notes |
|---|---|---|
| **Krea2T Strength** | `strength`, `token_rel_cap`, `global_multiplier`, `debug`, `profile_layout`*, `gain_profile`* | works **alone**; leaves `text_scale` at 1.0. *Optional, added in 1.5; defaults equal the old behaviour. |
| **Krea2T Text Scale** | `text_scale`, `debug` | works **alone**; leaves `strength` at 0 |
| *(both together)* | chain Strength -> Text Scale (either order) | |
| **Krea2T Fade** (Lab pack) | `late_floor`, `taper_start`, `taper_end`, `early_floor`, `fade_in_end` | `late_floor = 1.0` switches the fade off |
| **Krea2T Depth Release + Trust Region** (Lab pack) | `release_start`, `release_span`, `delta_cap` | experimental, off at defaults |
| **Krea2T Scope Guard** (Lab pack) | `partial_pass_scale`, `rope_train_grid` | protects refine / detailer passes |
| **Krea2T Skip-Layer Guidance** (Lab pack) | `skip_scale`, `skip_layers`, `skip_start`, `skip_end` | experimental, +1 forward per active step |
| **Krea2T Concept Steer** (Lab pack) | `steer_strength` + positive / negative conditioning | |
| **Krea2T Style Steer** (Lab pack) | `style_strength` + positive / negative conditioning | |

How they cooperate: each node clones the incoming MODEL, writes only **its own** settings into one shared config and re-registers the single
enhancer wrapper (the same wrapper, maths, guards and fail-safe as the Lab node). So order does not matter, a bypassed node simply contributes nothing,
and there is never a second wrapper to trip the "already active" guard. Settings of nodes that are not in the chain keep the pack defaults
(the default late-step fade therefore still applies unless a Fade node changes it). Do **not** mix these nodes with the older Advanced / Pro / Lab
nodes on the same MODEL (each family has its own wrapper; the outer one wins; since 1.5 a note is printed once when a MODEL carries settings from two families). The old nodes stay registered, so old workflows still load.

**Default late-step fade per node** (it multiplies `strength` and `text_scale` by a step envelope):

| Node | Default `late_floor` | Meaning |
|---|---|---|
| `ComfyUI-Krea2T-Enhancer`, `Krea2T Enhancer Advanced` (IDs shared with the original pack) | **1.0** (since 1.6.1) | no fade: the original pack's behaviour |
| `Krea2T Enhancer Pro`, `Krea2T Enhancer Lab`, `Krea2T Fade`, and the modular chain when no Fade node is present | **0.0** | taper 0.45 -> 0.85, an **unverified** heuristic |

Before 1.6.1 the first two also defaulted to 0.0, so a workflow saved with the original pack rendered differently here without any warning. Saved workflows
that never stored the optional fade widgets now get 1.0; to keep the old tapered look set `late_floor` to 0.0 explicitly.

Starting values that favour fewer extra items / artifacts: `strength 0.15`, `token_rel_cap 0.5`, `text_scale 1.2`, fade as in the supplied workflow,
Scope Guard `partial_pass_scale 0`, steers off. Change **one** thing at a time on a fixed seed: the point of the split is that each knob can now be
bypassed on its own. These values are judgement calls, not measured results (see the status table above).

## Nodes
| Node | Contents |
|---|---|
| `ComfyUI-Krea2T-Enhancer` (`attention_weighted_phrase.py`) | strength, debug + fade widgets |
| `Krea2T Enhancer Advanced` (`advanced.py`) | + `text_scale` |
| `Krea2T Enhancer Pro` (`advanced.py`) | + sampling window, ceiling/clamp, gain profile, fusion cache |
| **`Krea2T Enhancer Lab (experimental)`** (`advanced.py`) | Advanced + the experimental features below. **Every experimental widget defaults to OFF**, so Lab with defaults == Advanced. |
| **`Krea2T Natural Light Grade`** (`advanced.py`) | IMAGE -> IMAGE post-grade for a flat, bright, candid-daylight look (below) |
| `Krea2 Turbo Reference Sigmas (From Latent)` (`turbo_sigma_scheduler.py`) | schedule from the official code (`exp(mu)` shift, mu 1.15; ComfyUI's own `ModelSamplingFlux` uses the same formula) |

Shared math, patching and guards live in `_attention_weighting_layout.py`.

## Features
**Fade (all enhancer nodes).** `late_floor`, `taper_start`, `taper_end` (and `early_floor`, `fade_in_end`) scale `strength` and `text_scale` by a step envelope.
Progress is the position on the model's *absolute* schedule (partial-denoise passes such as refine/detailer start where they really sit, e.g. ~0.6 / ~0.8).
The defaults (0.45 / 0.85) are heuristics inspired by the guidance-interval idea (Kynkäänniemi et al. 2024, which is about CFG), not tuned on Krea 2.
Set `late_floor` 1.0 for the old constant behaviour.

**Experimental (Lab only):**
- *Depth release* (`release_start`, `release_span`). Hypothesis from reading ComfyUI's Krea2 code: every block RMS-normalises its input, so `text_scale` mostly makes text tokens update *less* per block.
  Release shrinks the text stream back to normal size over a window of blocks. Verified mechanically (releasing everything in block 0 reproduces the unscaled model exactly); the image effect is unverified.
- *Trust region* (`delta_cap` > 0). Runs the natural and the boosted prediction and limits their difference per location (smooth soft clip). +1 forward per active step.
- *Concept steer* (`steer_strength` + two encoded prompts). Shifts text tokens toward (positive - negative) concept encodings; 1.0 = 10% of each token's size. Refuses near-identical concepts. A nudge, not a trained control.
- *Skip-layer guidance* (`skip_scale`, `skip_layers`, `skip_start/end`). `v + s*(v - v_skipped)`; ComfyUI's built-in SLG cannot skip Krea2 blocks. Layers `8, 9, 10` are a guess (SD3.5's relative depth); sweep them.
  +1 forward per active step. Related: PAG (Ahn et al. 2024), arXiv 2608.14172.

- *Detail-pass guard* (`partial_pass_scale`). Multiplies the **whole** enhancer effect (strength, text_scale, steer) in partial-denoise passes (refine, detailer, img2img) and never touches a full base pass.
  0 = those passes see the plain model. Rationale: the text push composes the scene; re-applying it on an already composed, enlarged canvas can re-assert prompt objects everywhere
  (repeated "background" elements). Verified exactly through ComfyUI's real sampler; whether it removes your clones is unverified.
- *RoPE position fit* (`rope_train_grid`, EXPERIMENTAL). If the image-token grid (pixels / 16 per side) exceeds this value, positions are compressed to fit (position interpolation). A 2048x3072 refine canvas is a 128x192 grid; Krea documents Turbo for 1K-2K.
  Off by default; may soften fine detail. Uses the model's official `post_input` hook.

- *Style steer* (`style_strength` + `style_positive` / `style_negative`, Lab). A second, independent concept steer (same mechanism as the body-type steer) for the photographic *character*.
  Keep both concept prompts **scene-neutral**: describe the capture style, never the time or place, so one pair works for day, evening, night and indoor scenes without editing
  (your normal prompt decides the setting). Supplied pair: positive = "an unedited candid snapshot ... using only the light already in the scene, natural flat exposure, neutral colors, deep depth of field ... no studio lighting, no color grading, no retouching";
  negative = "a polished professional photoshoot with dramatic cinematic lighting, glowing rim light and soft bloom, shallow depth of field ..., heavy color grading, retouched glossy skin, HDR".
  Avoid words like "sunlight", "midday", "golden hour" in these two prompts: they would fight a night or indoor scene. Global look is decided early in sampling, which is where the step envelope keeps the steer strongest. Unverified on real images.

**Safety (always on).** Non-finite fusion tokens keep their reference value; fp16 input gain is limited to a safe range; an overflowing `text_scale` falls back to the unscaled value;
a step whose output is non-finite is re-run (or replaced by the natural prediction) with a warning.

## Natural Light Grade (image space)
Made after measuring one comparison image (a default render vs a "natural light" render), not by copying anyone's workflow. Measured differences of the natural look: lifted shadow floor (1st percentile 0.04 -> 0.10),
hotter highlights (95th 0.90 -> 0.99), ~13% less mid-scale contrast, ~20% less saturation, slightly less warmth, ~50% more fine texture. The node reproduces these with: shadow fill on an edge-preserving base layer (no halos),
a small black lift, a cubic highlight gain, desaturation, optional warmth removal and micro-contrast, with each image's median brightness preserved.
Calibrated on ONE pair, so treat the defaults as a starting point; `tools/calibrate_grade.py` measures how far it moves any image toward any reference you choose. On the reference it closes most of the gap for shadow floor, highlights, texture
and warmth, about half for saturation, and does **not** reduce mid-scale contrast (that metric gets worse). A tone grade cannot create the lighting geometry or camera realism of a real photo: use strength 0.5-0.7, and lower
`flatten_light` if dark clothing greys out. `adapt_to_scene` (on by default in the node) scales the grade per image by its median brightness (off below ~0.12, full above ~0.40), so night and dim scenes are left alone and bright daylight gets the full effect - no per-scene editing. Place it before film grain and save (the supplied workflow does). `micro_radius` (optional, default 2.0 px) sets the blur radius of the micro-contrast step; the old fixed value suited ~2K images, so lower it for ~1K and raise it for 4K.

## Known limits
- **NAG** (`iljung1106/ComfyUI-Krea2-NAG`) runs its own block loop: depth release and skip-layer guidance do nothing while it is enabled (a note is printed). Place the enhancer **before** NAG in the model chain
  (verified with the real NAG wrapper: after NAG it is silently skipped). With NAG on, the same `text_scale` is applied to the positive and negative text.
- **torch.compile** (`TorchCompileModel`): release and skip-layer guidance patch `block.forward` and are disabled for compiled blocks (a note is printed).
- Trust region / skip-layer guidance / the NaN re-run call the model more than once per step; nodes that assume one call per step (some caching nodes) may misbehave.
- ComfyUI's ordinary `(word:1.3)` prompt weights look misapplied for Krea2's 12-layer text output in the ComfyUI version inspected (by code reading and simulation; not run on a real encoder). Use the **Attention-Weighted Phrases** node below instead.
- Not tested: real fp8/fp16 GPUs, lowvram offloading, real Krea 2 weights, the ComfyUI browser UI. The workflow JSON was edited programmatically: links, layout and every saved value of this pack's nodes are verified against a live server's schemas, but it was never opened in the browser.

## Reliability
- **Fail-safe.** Every enhancer step is wrapped: if this pack's own logic raises (never the model), that step runs on the plain model, a single clear `INTERNAL ERROR` line is printed (max 3) and your generation continues.
  Errors from the model itself (OOM, interrupts, real failures) always propagate untouched. Set the environment variable `KREA2T_STRICT=1` to re-raise instead (the test suites do).
- **Self-disabling on layout drift.** If a future ComfyUI changes the Krea2 model so the pack's assumptions no longer hold, the node prints one note and the model runs unmodified instead of crashing.
- **Grade hardening.** NaN/inf pixels, 1-/2-/4+-channel images, tiny or empty batches, fp16/bf16 and junk `strength` values are handled; long frame batches are processed in ~24 MP chunks.
- **After updating ComfyUI or this pack, run:** the author's `test_comfy_e2e.py` and `test_fuzz_e2e.py` (not included here) (need a ComfyUI checkout, ~2 min), and `validate_workflow.py` (not included here) against your running server.
  All green means the patch points, the real sampler path and your saved workflow still agree.

## Tests (the author's suites are kept outside this package; only `test_pack_logic.py` is included) and what they prove
| Suite | Uses | Proves |
|---|---|---|
| `test_enhancer.py` | small stand-in model | maths, guards, widget schemas |
| `test_real_krea2.py` | ComfyUI's real `SingleStreamDiT`, tiny random weights | patch points and identities on the true architecture |
| `test_comfy_e2e.py` | real `BaseModel`, `ModelPatcher`, wrappers, `ModelSamplingFlux`, `comfy.sample.sample` (and the real NAG pack) | behaviour through ComfyUI's own sampler, incl. the fail-safe |
| `test_fuzz_e2e.py` | same real stack, random combinations of every Lab setting, latent sizes, steps, denoise, CFG | no exception, finite output, nothing left patched, neutral == plain |
| `test_fuzz_grade.py` | pure torch | hostile inputs to the grade (NaN, odd channels/dtypes/sizes, chunking) |
| `test_live_server.py` | a RUNNING ComfyUI 0.43 with the pack installed | registration/schemas of every node, workflow validation, the grade through the server's real pipeline |
| `test_ablation_tool.py` | none (plus a live run of the tool against a real server, done once) | run planning/patching of the sweep tool |
Random weights mean none of them says anything about image quality.

## License
MIT. This pack follows the node IDs, widget order and file layout of capitan01R's MIT-licensed ComfyUI-Krea2T-Enhancer, and `phrase_layout.py` / `phrase_encoder.py` are
ported from it (credit in `LICENSE`). Treat the pack as a derivative of that project and keep its copyright notice when redistributing.

## Added in 1.6.0: nodes from the original repo

**Krea2 Text Encode - Attention-Weighted Phrases** (`Krea2AttentionWeightedPhraseEncoder`, category Krea2/conditioning). Ported from capitan01R's
ComfyUI-Krea2T-Enhancer v1.5.0 (MIT) - `phrase_layout.py` and `phrase_encoder.py` are that code with only import/lazy-load changes.
Write `(phrase:weight)` in the prompt. The clean text is encoded normally and, inside Krea2's shared DiT blocks, `log(weight)` is added to the
attention logits where image queries read that phrase's text keys (weight 1.0 = exact no-op, 0 = suppress).
- Place it **after all LoRA loaders**; send its **MODEL** to the sampler and its **CONDITIONING** to positive. Both outputs must be used.
- The patched MODEL is tied to that prompt's token count. Any other conditioning sampled with it (a Face Detailer with its own prompt, for example)
  raises an error: give those passes the MODEL from *before* this node.
- Syntax: `(phrase:weight)`, weight 0 or more, **not nested**, and two weighted phrases must not touch the same token (separate them with plain text). Anything else
  stays literal text. A prompt with **no** annotation is encoded exactly like a normal Krea2 text encode and needs neither the tokenizer folder nor any check.
- Weighted prompts need ComfyUI's `comfy/text_encoders/qwen25_tokenizer` and `transformers`. If `transformers` is missing the node is skipped at load time with a
  console message; if the tokenizer folder is missing, or the CLIP does not tokenize like it (or truncates a very long prompt), the node raises a clear error instead of
  silently ignoring your weights.
- If the node is installed but never recognises a Krea2 shared attention block (a future ComfyUI changes the call), it prints one warning after 300 attention calls
  instead of silently doing nothing.
- It uses ComfyUI's `optimized_attention_override`, separate from this pack's DIFFUSION_MODEL wrapper, so it can sit next to the enhancer nodes. That
  combination has not been tested.

**Krea2 Selective LoRA Loader Model Only (Projection Split)** and **Krea2 - Projector + External MLP - LoRA Isolation** (`lora_selective.py`).
Written from the original README's description (not a copy): they filter a LoRA by tensor name (projector / rest of TextFusion / external text MLP) and
apply what is left through ComfyUI's model-only LoRA loading. The report output shows found/kept counts per branch. Untested against real Krea2 LoRAs.

**Not included:** *Krea2 - Virtual Image Conditioning* and *Krea2T Character LoRA - Image Only*. Their source folders (`krea2_conditioning/`,
`character_lora_image_only/`) could not be read, and they depend on ComfyUI internals that cannot be rebuilt reliably from a description.

## Added in 1.7.0: Krea2 Fine Tuner (texture-safe noise / grain cleanup)

**Krea2 Fine Tuner (texture-safe denoise)** (`Krea2FineTuner`, category Krea2/image) takes the decoded IMAGE and returns `image` plus `removed` (what it took out, around mid-grey,
amplified x8). It is an image node, not a model patch, on purpose: inside the sampler a latent cannot tell noise from texture, after decoding it can.
- **Chroma first.** Colour speckle is the most visible "fuzz". A luma-guided filter removes it; a colour edge with no luma edge (lips on skin) is detected and left alone.
- **Brightness grain** is removed with non-local means: a pixel is averaged only with pixels whose neighbourhood looks the same, so repeated structure such as hair strands survives
  while uncorrelated grain averages out. The removed part is then checked for spatial coherence and the coherent part (pores, fine texture) is put back (`texture_protect`).
- **Strand cleaning** (`hair_clean`) smooths along strongly oriented structures, never across, and only where the structure clearly stands out of the noise.
- The noise level is estimated from the flattest half of the image; set `noise_level` (0.01-0.03) if the auto value reads low. Diffusion grain is often correlated, which the estimate underrates.
- Put it **before** any sharpening (CAS, SeedVR2, micro-contrast): a sharpener amplifies noise, and cleaning afterwards is harder. Check `removed`: it should look like fine speckle; if pores
  or strands show up there, lower `luma_denoise` / `hair_clean` or raise `texture_protect`.
- Cost: about 30 full-image passes on one plane. Seconds on a GPU, tens of seconds on the CPU for a 6 MP image; it falls back to the CPU by itself if the GPU runs out of memory.

(Numbers and defaults of the first release were superseded in 1.9.0, see below.) Honest limits: it removes noise, it cannot invent or restore detail. Fuzzy hair that the model *generated* as fuzz (not noise on top of good strands) needs resolution/steps, not a denoiser.
Isolated weak pores are treated about like a blur would treat them. `hair_clean` smooths along ANY strongly oriented fine structure, not only hair: fabric weave, eyebrows and eyelashes can get a slightly brushed look, so set it to 0 for those images. It runs before a Face Detailer, so grain that the detailer re-introduces on faces is not cleaned (add a second Fine Tuner after it if that matters).

## Added in 1.9.0: the Fine Tuner keeps much more detail (presets, detail_protect, gentler colour filter)

A user report said the Fine Tuner removed "tons of intricate detailing". Testing on harder synthetic scenes (non-repeating skin texture, isolated fine lines, colour-only freckles) confirmed it and found the main cause:
the **colour (chroma) filter was far too wide**: at the old default it erased about **78 %** of colour-only detail (freckles, redness, veins, make-up) while removing 97 % of the colour noise. Changes:
- **Colour filter radius halved** and the default `chroma_denoise` lowered. Colour-only detail kept at the default: ~0.22 -> ~0.73 (0.85 with the gentle preset), colour noise still cut by about two thirds.
- **`detail_protect`** (new, default 0.8): non-local means keeps REPEATED structure but blurs UNIQUE detail. A pixel that found few look-alike patches is now pulled back towards the original
  (self-similarity-driven blending, after published work on detail-preserving NLM). Non-repeating skin texture kept: ~0.87 -> ~0.96 in the synthetic scene.
- **`preset`** dropdown (new): `detail first`, `balanced`, `clean (strong)`, `colour speckle only` (brightness is not touched at all, so it cannot remove brightness detail), or `custom` (use the sliders).
  A preset overrides chroma / luma / texture_protect / hair_clean / detail_protect; `strength` and `noise_level` always apply. In the browser the sliders mirror the preset and grey out (cosmetic, `krea2_easy.js`).
- New slider defaults: chroma 0.5, luma 0.3, texture_protect 0.75, hair_clean 0.2, detail_protect 0.8. Workflows saved earlier keep their own slider values (the two new inputs are appended last and default to `custom`),
  but they now get the gentler algorithm.
- Tried and dropped because they did not help in testing: a residue-power gate, a restore of the original mid-scale band, a PCA noise estimator (the current estimator is within about 8 % even on images with no flat area).
- Trade-off, stated plainly: at SNR near 1 you cannot keep every detail and remove every grain. `detail first` removes about half of the grain MSE, `balanced` about 60 %, `clean (strong)` about 70 % (synthetic scene).
  Always check the `removed` output.

## Added in 1.8.0: Krea2T Enhancer (Easy) - preset switches + custom value

**Krea2T Enhancer (Easy: presets + custom)** (`Krea2T-Enhancer-Easy`) is the Lab enhancer with the two numbers you change most turned into dropdowns:
- **strength**: 0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0 or `custom`
- **text_scale**: 0.5, 0.75, 1.0, 1.25, 1.5, 1.6, 1.75, 1.8, 2.0, 2.5, 3.0, 4.0 or `custom`
- Pick a preset and the `custom_...` box is ignored (the small web extension also mirrors the preset into the box and greys it out). Pick `custom` and the box is used, so any value
  (within strength 0-2, text scale 0.25-4) can be typed. Values outside the range are clamped, unreadable input falls back to 0.1 / 1.0, and nothing crashes.
- Every Lab option (fade, depth release, trust region, steers, skip-layer, scope guard) is still there, in the same order as in Lab, so a Lab node can be replaced one-to-one.
- The extension (`krea2_easy.js` (in the pack folder itself)) is cosmetic: without it the dropdowns and boxes still work exactly the same.
- It is its own family: do not chain it with Lab / Advanced / Pro nodes on the same MODEL (a note is printed if you do).

## Compatibility surface and known limitations

**What this pack relies on in ComfyUI (any of these changing can disable or break a node).** The enhancer is built to fail safe: when the layout does not match it prints one note and
runs the plain model; internal errors fall back to the plain model (with reminders at the 3rd, 10th, 100th ... occurrence) unless `KREA2T_STRICT=1`.
- Wrapper API: `comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL`, `ModelPatcher.clone / add_wrapper_with_key / remove_wrappers_with_key / get_model_object`, and the executor's `class_obj`.
- Krea 2 module layout: `txtfusion` (`layerwise_blocks`, `refiner_blocks`, `projector`), `txtmlp`, `blocks`, `txtlayers == 12`, `txtdim == 2560`, 28 shared blocks, and the fusion call signature.
- `transformer_options` keys: `sigmas`, `sample_sigmas`, `block_index`, `block_type`, `total_blocks`, `img_slice`, `optimized_attention_override` (and `patches/post_input` for the position fit). The phrase node
  warns after 300 attention calls if it never recognises a shared block.
- Text path: `clip.tokenize`, `clip.encode_from_tokens_scheduled`, the `qwen3vl_4b` token key, the Krea 2 chat template, and `comfy/text_encoders/qwen25_tokenizer`.
- Loading: `comfy.sd.load_lora_for_models`, `comfy.utils.load_torch_file`, `folder_paths.get_full_path_or_raise`; Fine Tuner: `comfy.model_management.get_torch_device`.
- Known blind spots: `torch.compile`, quantised (fp8 / GGUF) or offloaded layers whose `forward` is replaced, and other nodes that replace `optimized_attention_override` without chaining the previous one.
- The original capitan01R repository was deleted upstream; the phrase code was ported from a community mirror. Keep only one enhancer pack installed (shared node IDs).
- The classic `INPUT_TYPES` node style is used; ComfyUI is moving towards the newer schema API, which may require a port some day.
- The tests use stand-ins (no ComfyUI, no GPU). They cannot detect a change in ComfyUI itself, so run a real generation after every ComfyUI update.

**Fine Tuner limits.**
- Tuned and tested on synthetic scenes; real photographs may want different `luma_denoise` / `hair_clean`.
- One global noise level per image, assuming roughly white noise measured in gamma space. Real noise is stronger in shadows and diffusion grain is often correlated, so the automatic value can read low. Perfectly flat areas
  (clipped backdrops) are ignored in the estimate (1.7.1).
- For batches or video the estimate varies per image, which can flicker: set `noise_level` to a fixed value.
- It cannot restore detail, runs on the whole frame (no semantic mask), and is slow on the CPU (about 10 s for 6 MP in a NumPy proxy, around 850 MB of RAM; much faster on a GPU).
- NaN / inf values in the input are replaced (NaN -> 0, +inf -> 1) with a one-time console message; values outside 0-1 keep their range.

## Changelog
- **1.9.0** Fine Tuner: halved colour-filter radius, `detail_protect`, `preset` dropdown, new defaults (see above). The pack folder is now completely flat: `krea2_easy.js` and `test_pack_logic.py` sit next to the Python files and `WEB_DIRECTORY` is `"."`; there are no sub-folders any more.
- **1.8.0** Added `Krea2T Enhancer (Easy: presets + custom)` and its cosmetic web extension. No existing node changed.
- **1.7.1** Stress-test fixes. Fine Tuner: one NaN or inf pixel no longer turns the whole image into NaN; a large perfectly flat background (clipped white studio backdrop, letterbox bars) no longer makes the automatic noise estimate read zero and silently switch the cleanup off; HDR or out-of-range values keep their range instead of being clamped to 0-1.
  Enhancer wrapper: after the third internal error it now prints reminders at the 10th, 100th, ... occurrence instead of going silent. README gains the compatibility-surface and limitations section above. New regression tests.
- **1.7.0** Added `Krea2 Fine Tuner (texture-safe denoise)` (`finetuner.py`, image-space; no change to any existing node).
- **1.6.1** Fixes from a full code audit. **Behaviour change:** `ComfyUI-Krea2T-Enhancer` and `Krea2T Enhancer Advanced` default to no fade (`late_floor` 1.0), like the original pack
  (see the table above). Position fit (`rope_train_grid`) is no longer injected before the Krea2 layout check, so it can never touch a non-Krea2 model; integer position ids keep their
  fractional positions when compressed. Fusion cache (Pro) is keyed on the model's current weights, so changing LoRA strengths cannot serve a stale result. `gain_profile` typos are
  rejected (Pro and Strength print a note and use the reference profile) instead of silently becoming 1.0. Trust-region statistics are only computed with `debug`. Phrase encoder: prompts
  without annotations no longer depend on the tokenizer or hard-fail; a one-time warning if the weights would silently do nothing; the tokenizer folder is found through the installed
  `comfy` package; clearer truncation hint. Extras are imported with `importlib`. README license/provenance corrected. 40+ new offline checks in `test_pack_logic.py`.
- **1.6.0** Added the attention-weighted phrase encoder (ported, MIT, credit in LICENSE) and the two selective LoRA loaders. Extras load in isolated try/except blocks. No existing node changed.
- **1.5.0** Fixes from a code review. Mixed-family warning in `attach()` (one MODEL, two families). `Krea2 Turbo Reference Sigmas` no longer hard-fails when ComfyUI renames the model class (one-time note; the shift check still guards). `Krea2T Strength` exposes `profile_layout` and `gain_profile` (optional, last, defaults unchanged). Grade node gains optional `micro_radius` (default unchanged). README states which tests/tools are not shipped; added `test_pack_logic.py`. No default behaviour changed.
- **1.4.0** Modular nodes (`modular.py`): Strength and Text Scale as independent nodes; everything from `late_floor` to `style_strength` split into a Lab pack
  (Fade, Depth Release + Trust, Scope Guard, Skip-Layer, Concept Steer, Style Steer) sharing one config/wrapper. Order-independent, individually bypassable. Old nodes unchanged.
  Workflow: separate Negative Prompt + NAG group (bypass together), core `ConditioningZeroOut` feeding the sampler negatives, tidy non-overlapping layout.
- **1.3.0** Fail-safe wrapper + layout-drift self-disable; grade hardening (NaN, channels, chunking, NaN strength); scene-adaptive grade (`adapt_to_scene`); scene-neutral style prompts; `partial_pass_scale`, `rope_train_grid`, style steer;
  fixed the partial-pass position table (now uses ComfyUI's `percent_to_sigma`); new live-server, fuzz and workflow-validation tooling.
- **1.2.0** Lab node, depth release, trust region, concept steer, skip-layer guidance, real-sampler tests.
