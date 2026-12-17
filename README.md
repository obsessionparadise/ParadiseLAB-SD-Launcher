<p align="center">
  <img src="assets/banner.png" alt="ParadiseLAB - Stable Diffusion Multi-WebUI Launcher" width="100%">
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/obsessionparadise/ParadiseLAB-SD-Launcher/blob/main/SD_Multi_WebUI_Launcher_v3.ipynb">
    <img src="assets/open-in-colab.svg" alt="Open in Colab" width="560">
  </a>
</p>

<p align="center"><b>Click the button</b> - the notebook opens in Google Colab. Pick a GPU runtime and run the cells from top to bottom.</p>

<p align="center">
  <img src="https://visitor-badge.laobi.icu/badge?page_id=obsessionparadise.ParadiseLAB-SD-Launcher&left_color=%23312E81&right_color=%238B5CF6&left_text=Visitors" alt="Visitors">
  <img src="https://img.shields.io/github/stars/obsessionparadise/ParadiseLAB-SD-Launcher?style=flat&color=8B5CF6&label=Stars" alt="Stars">
</p>

---

## What it does

One notebook that installs, configures and launches a Stable Diffusion WebUI on a free Google Colab GPU, and gives you a public link to open it from any browser.

**Supported WebUIs:** ComfyUI · Forge Neo · Forge Classic · A1111 · SD.Next · InvokeAI

## Run order

| Cell | Purpose |
|---|---|
| 1 | Install the WebUI (and your custom nodes, for ComfyUI) |
| 2 | Launch arguments and public-link options |
| 3 | Choose models |
| 4 | Download models |
| 5 | Tunnel tokens and notifications (optional) |
| 6 | Launch |
| 7 | Maintenance (update, repair, backup, clear caches, terminate session) |

## What is inside (in simple words)

### Cell 1 - Install
- **Pick your WebUI.** ComfyUI, Forge Neo, Forge Classic, A1111, SD.Next or InvokeAI. The notebook downloads it and sets up everything it needs, including the right PyTorch for your GPU.
- **Google Drive (optional).** Turn it on and your LoRAs, outputs, input images and settings are saved in your Drive, so you don't lose them when Colab disconnects. For ComfyUI, your workflows are saved too.
- **Safe passwords.** CivitAI and Hugging Face keys are read from Colab Secrets, so you don't have to paste them anywhere.
- **Add-ons for A1111 / Forge:** ADetailer (installed automatically), Tag Autocomplete and SD Hub.
- **Add-ons for ComfyUI:** ComfyUI-Manager (automatic), Impact Pack + Subpack, KJNodes, SeedVR2 Upscaler, Essentials, rgthree, Swwan and Logic-Redux. Tick the ones you want.
- **Your own custom nodes.** Put them in the `custom_nodes/` folder of this repo and they are installed into ComfyUI for you. See [`custom_nodes/README.md`](custom_nodes/README.md).
- **Speed boosters for T4 (ComfyUI).** SageAttention and FlashAttention can be built for you. They are tested first and only switched on if they really work and are fast enough. The finished build can be saved on Drive so the next session skips the long build.
- **Swap file.** Adds extra "slow memory" on disk to help stop the dreaded "Killed" out-of-memory crash.
- **Tunnels downloaded up front.** Cloudflare, Pinggy, ngrok, zrok and Gradio's share tunnel are all fetched here, so launching later doesn't wait for any download. If one can't be downloaded, Cell 6 simply tries again when you pick it.
- **Disk cleaner.** Deletes leftover download copies after installing, to free several GB.
- **No double work.** Run a cell twice and it won't download again what is already installed.
- **Wrong-box warning.** If you tick an add-on for a different WebUI (for example a Forge add-on while installing ComfyUI), it is skipped and you get a clear notice.
- **Clean screen.** When it finishes, the long log folds into one green line. Open "Show log" to read it. If something fails, the full log stays visible.

### Cell 2 - Launch arguments
- **Automatic settings.** The notebook picks the best launch flags for your WebUI, your GPU and your RAM. You don't have to know any of them.
- **Public link options.** Cloudflare, Pinggy, ngrok, zrok, Gradio, or "all three" at once, so if one link is slow you can use another. A dead tunnel restarts itself.
- **ComfyUI colour themes.** 8 flat, paper-style themes (ParadiseLAB Violet, Midnight Blue, Forest, Sunset, Rose Light, Paper White, Kraft Paper, High Contrast). You can choose one as the default.
- **ComfyUI performance mode.** Makes the canvas lighter and smoother and shrinks the data sent through the tunnel. Your old settings are saved first, so you can go back.
- **Auto-backup.** Saves your models every N minutes while ComfyUI runs (0 = off).

### Cell 3 and 4 - Choose and download models
- **Ready-made models.** Z-Image Turbo, Krea 2 (FP8 or GGUF) and SRPO Flux GGUF (the text encoders and VAE it needs come along). For ComfyUI, the SAM model that Impact Pack needs is downloaded automatically in the background - nothing to tick.
- **SDXL checkpoints.** Illustrious XL, Animagine XL and WAI Illustrious.
- **Your own links.** Paste links for checkpoints, LoRAs, VAEs, upscalers, text encoders, ADetailer models and Ultralytics models. Hugging Face, CivitAI, direct links and Drive paths all work.
- **Segmentation models (YOLO).** Choose *Essentials* or *Everything* and the segmentation models from [Anzhc/Anzhcs_YOLOs](https://huggingface.co/Anzhc/Anzhcs_YOLOs) (faces, eyes, head+hair, and more) are downloaded into the right folder for your WebUI: ComfyUI `models/ultralytics/segm`, A1111 and Forge `models/adetailer`, SD.Next `models/yolo`. For ComfyUI they are also added to the Impact Subpack whitelist so they load. Weights licence: AGPL-3.0.
- **Smart downloading.** Fast downloads, a disk-space check first, retries when a link fails, and files you already have are skipped. Models go to the right folder for the WebUI you chose.
- **Heads-up.** Z-Image and Krea 2 only run on newer WebUIs (ComfyUI, Forge Neo, SD.Next). On the others, the notebook skips them and tells you.

### Cell 5 - Optional extras
- **ngrok / zrok tokens**, if you want to use those tunnels.
- **Discord or Telegram message** when your link is ready, so you can walk away while it starts.

### Cell 6 - Launch
- Starts your WebUI and prints your public link(s) in one clear box. The tunnels were already downloaded in Cell 1, so there is no waiting for them.
- If it crashes, it tries again (up to 3 times) and tells you the likely reason, for example running out of RAM.
- Press Stop to shut it down cleanly.

### Cell 7 - Maintenance
Pick one action from the list:

| Action | What it does |
|---|---|
| Show Status | Shows what is installed and running |
| Show Recent Outputs | Shows your latest images |
| Update Everything | Updates the WebUI and its extensions |
| Repair Installation | Fixes a broken Python environment or a stuck git repo |
| Kill Stuck WebUI Process | Frees the port if an old run is still holding it |
| Clear Caches | Frees disk space |
| Backup / Restore Models | Saves your models before a reinstall and puts them back after |
| Delete WebUI | Removes the WebUI and its environment (models are kept if you backed them up) |
| Full Wipe | Removes everything, including models and saved settings |
| Terminate Colab Session | Stops everything and deletes the runtime |

The destructive actions (Delete, Full Wipe, Terminate) only run if you tick the confirm box.

## How it compares to other launchers

There are several good Stable Diffusion notebooks. They aim at different needs, so here is a fair side-by-side to help you choose. It is based on each project's public README, wiki and code as of November 2026. Projects change, so check their pages for the latest.

| | **ParadiseLAB Launcher** (this repo) | [**segsmaker**](https://github.com/gutris1/segsmaker) | [**fast-stable-diffusion**](https://github.com/TheLastBen/fast-stable-diffusion) | [**camenduru colabs**](https://github.com/camenduru/stable-diffusion-webui-colab) |
|---|---|---|---|---|
| **WebUIs** | ComfyUI, Forge Neo, Forge Classic, A1111, SD.Next, InvokeAI | A1111, Forge, ReForge, Forge Classic, Forge Neo, ComfyUI, SwarmUI | A1111, ComfyUI, plus DreamBooth training | Mostly A1111, in many one-model notebooks |
| **Platforms** | Google Colab | Google Colab, Kaggle, SageMaker Studio Lab | Colab (Pro-oriented), RunPod, Paperspace | Google Colab |
| **How you use it** | One notebook, form fields, 7 cells | Click-to-choose widget panel | Separate notebook per tool | One notebook per model |
| **Public link options** | Cloudflare, Pinggy, ngrok, zrok, Gradio, or several at once | Cloudflare, Pinggy, ngrok, zrok | Not the focus | Not the focus |
| **Your own ComfyUI nodes from GitHub** | Yes, from the repo's `custom_nodes/` folder | Not listed in its README | Not listed | Not listed |
| **Built-in maintenance (repair, backup, update, clean-up)** | Yes, Cell 7 | Not listed in its README | Not listed | Not listed |
| **Training (DreamBooth)** | No | No | Yes | Some notebooks |
| **Project age and community** | New | Active since 2023, 1,000+ commits, Discord, Discussions | One of the best-known, 7,000+ stars | Large, very widely forked, older |
| **License** | MIT | MIT | MIT | Unlicense |

"Not listed" means I could not find it in that project's public README or wiki. It may still exist. If you know better, please open an issue and I will correct this table.

### Where this repo is a good fit
- You want **InvokeAI or SD.Next**, which the other launchers above do not list.
- You use **ComfyUI** and want your own custom nodes installed automatically from GitHub.
- You want **maintenance tools** in the same notebook: repair, backup and restore, update, clear caches, kill a stuck process.
- You want automatic launch settings chosen from your GPU and RAM, and a result log that folds into one line.
- You are on a **T4** and want to try the optional SageAttention / FlashAttention builds, which are tested before they are switched on.

### Where another launcher may suit you better
- **segsmaker** if you use **ReForge or SwarmUI**, or want to run on **Kaggle or SageMaker Studio Lab**. Its code also appears to download a prebuilt Python environment, which can make installs faster than building one from scratch. It has a longer track record and an active Discord.
- **fast-stable-diffusion** if you want to **train** (DreamBooth), or you work on RunPod or Paperspace.
- **camenduru colabs** if you want a simple, single-purpose notebook for one specific model.

### Honest limits of this repo
- It is **new**. It has been tested on fewer Colab setups than long-running projects, so please report anything that breaks.
- It targets **Google Colab only** for now.
- The first install builds the Python environment on the spot (PyTorch and dependencies), so it can take longer than a prebuilt environment. Re-runs skip what is already installed.
- Some WebUIs (for example Z-Image and Krea 2 support) need the newer ones: ComfyUI, Forge Neo or SD.Next.

## Safety and trust

- **Delete WebUI** and **Full Wipe** only ever act on the WebUI's own folder inside `/content`. They refuse anything else (Google Drive, `/content` itself, a symlink) and say so, and a failed delete is reported as a failure.
- Custom nodes from your GitHub repo run their `requirements.txt`: only point the launcher at a repository you control or fully trust.
- Prefer Colab Secrets over typing tokens into the form (see below).
- A full list of what was audited, fixed and deliberately left alone is in [`AUDIT_REPORT.md`](AUDIT_REPORT.md); changes are in [`CHANGELOG.md`](CHANGELOG.md).

## Your own ComfyUI custom nodes

Drop your nodes into the [`custom_nodes/`](custom_nodes) folder of this repository. When you install ComfyUI (Cell 1) they are downloaded from GitHub and installed automatically - no manual copying. Details and rules are in [`custom_nodes/README.md`](custom_nodes/README.md).

## API keys and tokens

Never type secrets into the notebook before committing it - they would be saved in the file. Use **Colab Secrets** (the key icon in Colab's left sidebar) and switch on *Notebook access*. Names the notebook looks for:

`CIVITAI_API_KEY` · `HF_TOKEN` · `NGROK_AUTHTOKEN` · `ZROK_TOKEN` · `DISCORD_WEBHOOK_URL` · `TELEGRAM_BOT_TOKEN`

## License

MIT - see [`LICENSE`](LICENSE).
