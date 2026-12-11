"""
Upload the trained checkpoints to a PRIVATE Hugging Face model repository,
from which the hosted web interface downloads them at start-up.

Before running it, sign in once with your own Hugging Face account:
    .venv\\Scripts\\hf.exe auth login

Then, from the UC_Vision_AI folder:
    .venv\\Scripts\\python.exe scripts/upload_weights.py <username>/ucvision-weights
"""

from pathlib import Path
import sys

from huggingface_hub import HfApi

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
WEIGHTS = [
    "ordinal_best_model.pth", "ordinal_seed1_best_model.pth", "ordinal_seed2_best_model.pth",
    "convnext_reg_best_model.pth", "convnext_reg_s1_best_model.pth", "convnext_reg_s2_best_model.pth",
]


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    repo = sys.argv[1]
    missing = [w for w in WEIGHTS if not (MODEL_DIR / w).exists()]
    if missing:
        sys.exit(f"Missing checkpoints in {MODEL_DIR}: {', '.join(missing)}")

    api = HfApi()
    api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
    if not api.model_info(repo).private:
        sys.exit(f"{repo} exists and is PUBLIC: make it private on huggingface.co first.")
    for name in WEIGHTS:
        print("Uploading", name, "...", flush=True)
        api.upload_file(path_or_fileobj=MODEL_DIR / name, path_in_repo=name,
                        repo_id=repo, repo_type="model")
    print(f"Done: {len(WEIGHTS)} files in the private repository {repo}.")


if __name__ == "__main__":
    main()
