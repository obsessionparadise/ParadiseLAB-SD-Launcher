// Krea2 pack, cosmetic helpers (everything here only changes how the widgets LOOK; the Python nodes resolve all values themselves,
// so if this file fails to load or something below breaks, results do not change).
//  1) Krea2T Enhancer (Easy): picking a preset mirrors it into the custom box and greys the box out; choose "custom" to unlock it.
//  2) Krea2 Fine Tuner: picking a preset mirrors its numbers into the sliders and greys them out; choose "custom" to unlock them.
import { app } from "../../scripts/app.js";

console.log("[Krea2 Easy] web extension loaded"); // visible in the browser console (F12) if the file was picked up

const EASY = "Krea2T-Enhancer-Easy";
const FT = "Krea2FineTuner";
const EASY_PAIRS = [["strength", "custom_strength"], ["text_scale", "custom_text_scale"]];
// Must stay identical to PRESETS in finetuner.py (a test compares them).
const FT_PRESETS = {
  "detail first": {"chroma_denoise": 0.35, "luma_denoise": 0.2, "texture_protect": 0.85, "hair_clean": 0.1, "detail_protect": 1.0},
  "balanced": {"chroma_denoise": 0.5, "luma_denoise": 0.3, "texture_protect": 0.75, "hair_clean": 0.2, "detail_protect": 0.8},
  "clean (strong)": {"chroma_denoise": 0.7, "luma_denoise": 0.55, "texture_protect": 0.6, "hair_clean": 0.3, "detail_protect": 0.6},
  "colour speckle only": {"chroma_denoise": 0.5, "luma_denoise": 0.0, "texture_protect": 0.75, "hair_clean": 0.0, "detail_protect": 0.8}
};
const FT_SLIDERS = ["chroma_denoise", "luma_denoise", "texture_protect", "hair_clean", "detail_protect"];

function find(node, name) { return (node.widgets || []).find((w) => w.name === name); }
function redraw() { if (app.graph) app.graph.setDirtyCanvas(true, true); }
function hook(node, widget, sync) {
  const original = widget.callback;
  widget.callback = function () {
    const result = original ? original.apply(this, arguments) : undefined;
    sync();
    return result;
  };
  node.__krea2Sync = node.__krea2Sync || [];
  node.__krea2Sync.push(sync);
  sync();
}

function setupEasy(node) {
  for (const [comboName, boxName] of EASY_PAIRS) {
    const combo = find(node, comboName);
    const box = find(node, boxName);
    if (!combo || !box) continue;
    hook(node, combo, () => {
      const custom = String(combo.value).toLowerCase() === "custom";
      if (!custom) {
        const v = parseFloat(combo.value);
        if (!Number.isNaN(v)) box.value = v;
      }
      box.disabled = !custom;
      if (box.options) box.options.read_only = !custom;
      redraw();
    });
  }
}

function setupFineTuner(node) {
  const preset = find(node, "preset");
  if (!preset) return;
  hook(node, preset, () => {
    const bundle = FT_PRESETS[String(preset.value).toLowerCase()];
    for (const name of FT_SLIDERS) {
      const w = find(node, name);
      if (!w) continue;
      if (bundle && name in bundle) w.value = bundle[name];
      w.disabled = !bundle;
      if (w.options) w.options.read_only = !bundle;
    }
    redraw();
  });
}

function setup(node) {
  try {
    if (!node || node.__krea2Ready) return;
    if (node.comfyClass === EASY) setupEasy(node);
    else if (node.comfyClass === FT) setupFineTuner(node);
    else return;
    node.__krea2Ready = true;
  } catch (e) {
    console.warn("[Krea2 Easy] could not set up the preset switches:", e);
  }
}

app.registerExtension({
  name: "Krea2.EnhancerEasy",
  nodeCreated(node) { setup(node); },
  loadedGraphNode(node) {
    setup(node);
    try { (node.__krea2Sync || []).forEach((f) => f()); } catch (e) { /* cosmetic only */ }
  },
});
