# Audit report - SD Multi-WebUI Launcher v3

Scope: all 7 cells (about 8,000 lines). Method: static analysis (pyflakes, AST scans for risky constructs), line-by-line review of the
destructive, network and download code, and **dynamic tests** that run the real cell code against a local HTTP server, corrupted state
files and a fake Google Drive. 137 automated checks, all passing after the fixes.

## Findings and fixes

| ID | Severity | Finding | How it was found | Fix |
|---|---|---|---|---|
| F1 | **High** | *Delete WebUI*, *Full Wipe* and *Repair* trusted `REPO_DIR` from the state file with no validation, and hid failures (`ignore_errors`). A damaged state file pointing at `/content` deleted everything under it, **including the live `/content/drive` Google Drive mount**. | Reproduced with a fake Drive: files were deleted. | New `_require_repo_dir()`: the target must be a direct sub-folder of `/content`, not Drive, not a mount, not a symlink, and must match the installed WebUI's folder name. Deletes are now verified (`_rmtree_checked`) and report failure instead of a false "[OK] Deleted". |
| F2 | **High** | (introduced by my earlier tunnel pre-install) Step 1 pip-installed `gradio`, `websockets` and `httpx` into Colab's own Python for every user, which can upgrade packages Colab itself depends on. | Code review. | Step 1 no longer installs them. It only installs the tiny `pyngrok` package. Gradio's helper is prefetched only if Colab already has gradio; otherwise Step 6 sets it up on first use, as before. |
| F3 | Medium | URL filenames were never URL-decoded: `My%20Model.safetensors` was saved with a literal `%20`. `.`/`..`/control characters were not rejected. | Reproduced on disk. | `_clean_filename()` (decode, strip folders and control characters, reject empty/`.`/`..`, cap at 200 chars). |
| F4 | Medium | If Step 3 was never run, Step 4 silently downloaded ~10 GB (Z-Image) because the code default was `True` while the form default is `False`. | Reproduced. | Default is now `False`. |
| F5 | Medium | No protection against network stalls, and 80+ subprocess calls without a timeout: a dropped connection could hang a step forever. | AST scan. | Step 1 and Step 4 set git low-speed limits and pip/uv timeouts and retries (`setdefault`, user values win). Verified: git aborts a stalled server in 3 s. aria2c already had `--timeout` and `--max-tries`. |
| F6 | Medium | `urlretrieve` without a timeout in Step 6's zrok fallback. | Code review. | Replaced with `urlopen(timeout=60)`. |
| F7 | Medium | SD.Next detector models were placed in `models/adetailer`, but SD.Next reads `models/yolo`. | Verified against SD.Next's documentation. | Registry corrected (this also fixes your own *ADetailer models* links on SD.Next). |
| F8 | Medium | `.pt`, `.pth` and `.ckpt` files were only size-checked: a truncated file or a small HTML error page passed as a valid model. | Code review + test. | New `_is_valid_torch_file()` (zip archive or pickle stream; cut-off zips have no end record and are rejected). |
| F9 | Low | Downloaded tunnel programs (cloudflared, zrok) were not integrity-checked. | Code review. | ELF header check; an error page saved as a program is refused and removed. |
| F10 | Low | The state file (holds tokens) was created world-readable, then `chmod`ed. | Code review + test. | Created with mode 600 from the first byte. |
| F11 | Low | Cosmetic: duplicate imports, an f-string without placeholders. | pyflakes. | Fixed where safe (Step 1: 7 warnings to 4; the rest are intentional availability probes). |
| F12 | Medium | `tarfile.extractall()` on a downloaded archive without a filter (path-traversal pattern, CVE-2007-4559). | Code review. | `filter="data"`, with a manual path check on Pythons that lack it. Verified with a malicious archive. |
| F13 | Medium | HuggingFace URLs with spaces were passed to `hf_hub_download` still percent-encoded, so the fast route always 404'd and only the slower aria2c fallback worked. | Found in the second review pass, on the new feature. | `_parse_hf_url` now decodes. Verified with a Hub-faithful fake. |

## New feature: Anzhc segmentation models (`Anzhc/Anzhcs_YOLOs`)

Step 3 has a new choice, **Segmentation models (YOLO)**: *Off* / *Essentials* (face v4 and v3, face 1024, eyes, head+hair) / *Everything*
(adds the other face versions, gendered faces, breasts and drones). Only segmentation weights are offered; the repo's two classification
files are excluded. Step 4 asks the repo for its real file list first, so a renamed or removed file is a calm note, not a failure.

| WebUI | Folder |
|---|---|
| ComfyUI | `models/ultralytics/segm` (Impact Subpack: *UltralyticsDetectorProvider*) |
| A1111, Forge Classic, Forge Neo | `models/adetailer` (ADetailer) |
| SD.Next | `models/yolo` (Detailer) |
| InvokeAI | none: skipped with a note |

ComfyUI: the Impact Subpack loads unknown `.pt` files in PyTorch's safe mode, which rejects Ultralytics checkpoints, and its documented fix
is to list the trusted file's base name in `user/default/ComfyUI-Impact-Subpack/model-whitelist.txt`. Step 4 adds exactly the names it
downloaded (idempotent, your own entries and comments are kept). Licence of the weights: AGPL-3.0.

## Residual risks (not fixed, on purpose)

* **Not run end to end on real Colab.** The full Step 1 install (GPU, PyTorch) and a real WebUI launch cannot run in the test sandbox. Every
  piece that can run here was run; the first real-Colab run is still the final check.
* **Moving upstream targets.** Extensions, WebUIs and pip packages come from their default branches / latest releases. Pinning commits would
  freeze the notebook against upstream fixes; *Repair* and *Update Everything* exist for breakage.
* **Tunnel programs from `releases/latest`** are checked for being real Linux programs, not against a published checksum.
* **Pinggy uses `StrictHostKeyChecking=no`** (its host key changes; inherent to that service).
* **Tokens are stored in the state file** (mode 600) on the throw-away Colab VM. Use Colab Secrets rather than typing tokens into the form.
* **Duplicate helper functions** (`_log`, `save_state`, ...) are defined per cell, so behaviour could drift if only some cells are updated.
* **Anzhc's YOLO11 files** (`y11n`) need a recent `ultralytics`; older installs may fail to load them. The YOLOv8 files always work.
* **The Impact Subpack whitelist format** was taken from the Subpack's own file header; it was verified by test against that format, not
  by loading a model in a live ComfyUI.
