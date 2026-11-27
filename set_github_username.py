#!/usr/bin/env python3
"""Fill in your GitHub details once, in every file that needs them.

    python set_github_username.py YOUR_NAME                 # repo name stays ParadiseLAB-SD-Launcher
    python set_github_username.py YOUR_NAME My-Repo-Name    # if you named the repository differently

Run it BEFORE your first commit (or again after renaming the repository). It edits README.md and the notebook.
"""
import glob
import os
import re
import sys

PLACEHOLDER_USER = "YOUR_GITHUB_USERNAME"
DEFAULT_REPO = "ParadiseLAB-SD-Launcher"


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    user = sys.argv[1].strip()
    repo = sys.argv[2].strip() if len(sys.argv) == 3 else None
    if not re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})", user):
        sys.exit(f"'{user}' is not a valid GitHub username.")
    if repo is not None and not re.fullmatch(r"[A-Za-z0-9_.-]+", repo):
        sys.exit(f"'{repo}' is not a valid repository name.")
    here = os.path.dirname(os.path.abspath(__file__))
    files = [os.path.join(here, "README.md")] + glob.glob(os.path.join(here, "*.ipynb"))
    changed = 0
    for path in files:
        if not os.path.isfile(path):
            continue
        with open(path, encoding="utf-8") as f:
            text = f.read()
        new = text.replace(PLACEHOLDER_USER, user)
        if repo:
            new = new.replace(DEFAULT_REPO, repo)
        if new != text:
            with open(path, "w", encoding="utf-8") as f:
                f.write(new)
            changed += 1
            print("updated", os.path.basename(path))
    if not changed:
        print("Nothing to change - the placeholder is already replaced (or the files are missing).")


if __name__ == "__main__":
    main()
