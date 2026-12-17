# Changelog

## Audit release (v3, fixed)

**Safety**
- Delete WebUI / Full Wipe / Repair can no longer touch Google Drive, `/content` itself, or any folder that isn't the installed WebUI's own; failed deletes are reported honestly.
- Tar archives are extracted safely; downloaded tunnel programs are checked; the state file is private from its first byte.

**Reliability**
- Network stalls (git, pip, uv) now fail and retry instead of hanging; zrok fallback download has a timeout.
- `.pt` / `.pth` / `.ckpt` downloads are validated (truncated files and error pages are rejected).
- Filenames from URLs are decoded and sanitised (`%20` becomes a space); HuggingFace links with spaces use the fast route.
- Step 4 no longer downloads Z-Image unless you picked it.
- Step 1 no longer installs gradio / websockets / httpx into Colab's own Python.

**Correctness**
- SD.Next detector models go to `models/yolo`.

**New**
- Step 3: *Segmentation models (YOLO)* - Anzhc's segmentation models, placed in the right folder for ComfyUI, A1111, Forge and SD.Next, with the ComfyUI Impact Subpack whitelist handled.

See `AUDIT_REPORT.md` for the evidence behind each item.
