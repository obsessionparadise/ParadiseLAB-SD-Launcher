# custom_nodes

Put your own ComfyUI custom nodes in this folder. When you install ComfyUI with the launcher notebook
(**Cell 1**), everything in here is downloaded from GitHub and copied into `ComfyUI/custom_nodes/` automatically.

## What you can add

| You add | Example | Result |
|---|---|---|
| A node pack (a folder with `__init__.py`) | `custom_nodes/MyNodes/__init__.py` | copied as a folder |
| A single node file | `custom_nodes/my_node.py` | copied as a file |
| `requirements.txt` inside a pack | `custom_nodes/MyNodes/requirements.txt` | installed with pip (see below) |

## Rules the launcher follows

- Names starting with `.` or `_`, `README*` files and symlinks are ignored. That is why `_example_hello_node/` is not installed - rename it (drop the underscore) to use it as a starting point.
- A pack's `requirements.txt` is installed, except `torch`, `torchvision`, `torchaudio`, `numpy`, `xformers` and `onnxruntime*` (the launcher keeps those CUDA-matched) and pip option lines such as `-r other.txt` or `--index-url ...`.
- `install.py` scripts are **not** run.
- A pack that already exists in ComfyUI but was **not** installed from your repo (for example one added by ComfyUI-Manager) is never overwritten - rename yours instead.
- Delete a pack from this folder on GitHub and it is removed from ComfyUI the next time Cell 1 runs.
- Re-running Cell 1 always pulls the latest version from GitHub.

## Trust

The launcher runs the `requirements.txt` of whatever is in this folder. Only point it at a repository you control or fully trust.

## Don't commit

Large model files, API keys, tokens or personal data. This folder is for code.
