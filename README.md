<p align="center">
  <img src="assets/banner.png" alt="ParadiseLAB - Stable Diffusion Multi-WebUI Launcher" width="100%">
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/ParadiseLAB-SD-Launcher/ParadiseLAB-SD-Launcher/blob/main/SD_Multi_WebUI_Launcher_v3.ipynb">
    <img src="assets/open-in-colab.svg" alt="Open in Colab" width="560">
  </a>
</p>

<p align="center"><b>Click the button</b> - the notebook opens in Google Colab. Pick a GPU runtime and run the cells from top to bottom.</p>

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

## Your own ComfyUI custom nodes

Drop your nodes into the [`custom_nodes/`](custom_nodes) folder of this repository. When you install ComfyUI (Cell 1) they are downloaded from GitHub and installed automatically - no manual copying. Details and rules are in [`custom_nodes/README.md`](custom_nodes/README.md).

## Publishing your own copy (maintainer setup)

1. Create a **public** GitHub repository and upload everything in this folder.
2. Run once, before your first commit, to fill in your GitHub name everywhere (button link and the notebook's custom-node setting):
   ```bash
   python set_github_username.py YOUR_NAME                  # if your repo is called ParadiseLAB-SD-Launcher
   python set_github_username.py YOUR_NAME YOUR_REPO_NAME   # if you named the repo differently
   ```
3. Commit and push. The **Open in Colab** button now launches your notebook.

Colab can only read **public** repositories this way. If the repository is private, the button and the custom-node download will not work.

## API keys and tokens

Never type secrets into the notebook before committing it - they would be saved in the file. Use **Colab Secrets** (the key icon in Colab's left sidebar) and switch on *Notebook access*. Names the notebook looks for:

`CIVITAI_API_KEY` · `HF_TOKEN` · `NGROK_AUTHTOKEN` · `ZROK_TOKEN` · `DISCORD_WEBHOOK_URL` · `TELEGRAM_BOT_TOKEN`

## License

MIT - see [`LICENSE`](LICENSE).
