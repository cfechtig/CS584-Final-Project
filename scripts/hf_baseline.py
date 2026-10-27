"""Download (or publish) the Experiment 1 baseline artifacts from the team's Hugging Face dataset repo.

    python scripts/hf_baseline.py fetch                 # val logits + all N-best decodes (~120 MB)
    python scripts/hf_baseline.py fetch --lm            # + the baseline LM folder (2.1 GB), for decoding new logits
    python scripts/hf_baseline.py fetch --lm --all-lms  # + the "as-is" LM too
    python scripts/hf_baseline.py upload                # maintainers: push local artifacts (needs `huggingface-cli login`)

Files land where the pipeline expects them (b2t/paths.py):
    logits/val.npz                -> outputs/logits/val.npz
    decodes/val__*.jsonl          -> outputs/decodes/
    ngram_lms/<name>/TLG.fst ...  -> nejm-brain-to-text/data/ngram_lms/<name>/
Repo: paths.HF_REPO (override with B2T_HF_REPO). Env: either.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from b2t import paths  # noqa: E402

BASELINE_LM = "owt2_3gram_1pct_clean_p1e-8"
ALL_LMS = [BASELINE_LM, "owt2_3gram_1pct_asis_p1e-8"]
LM_FILES = ["TLG.fst", "words.txt", "build.json"]
# repo folder -> local folder
DESTS = {"logits": paths.LOGITS_DIR, "decodes": paths.DECODES_DIR, "ngram_lms": paths.NGRAM_DIR}


def fetch(lms: list[str]):
    from huggingface_hub import hf_hub_download, list_repo_files

    files = list_repo_files(paths.HF_REPO, repo_type="dataset")
    wanted = [f for f in files if f.startswith(("logits/", "decodes/"))]
    wanted += [f"ngram_lms/{lm}/{n}" for lm in lms for n in LM_FILES]
    missing = sorted(set(wanted) - set(files))
    if missing:
        sys.exit(f"Not in {paths.HF_REPO}: {missing}")
    for f in wanted:
        top, rel = f.split("/", 1)
        dest = DESTS[top] / rel
        if dest.exists():
            print(f"have  {dest}")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        # download into a staging dir on the same filesystem, then move into place
        stage = DESTS[top].parent / ".hf_staging"
        got = Path(hf_hub_download(paths.HF_REPO, f, repo_type="dataset", local_dir=stage))
        os.replace(got, dest)
        print(f"got   {dest}")
    for root in DESTS.values():
        shutil.rmtree(root.parent / ".hf_staging", ignore_errors=True)


def upload(lms: list[str]):
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(paths.HF_REPO, repo_type="dataset", exist_ok=True)
    readme = paths.REPO_ROOT / "experiments" / "exp1_ngram_baselines" / "HF_README.md"
    api.upload_file(path_or_fileobj=str(readme), path_in_repo="README.md", repo_id=paths.HF_REPO,
                    repo_type="dataset")
    api.upload_file(path_or_fileobj=str(paths.LOGITS_DIR / "val.npz"), path_in_repo="logits/val.npz",
                    repo_id=paths.HF_REPO, repo_type="dataset")
    api.upload_folder(folder_path=str(paths.DECODES_DIR), path_in_repo="decodes", repo_id=paths.HF_REPO,
                      repo_type="dataset", allow_patterns=["val__*.jsonl", "val__*.config.json"])
    for lm in lms:
        api.upload_folder(folder_path=str(paths.NGRAM_DIR / lm), path_in_repo=f"ngram_lms/{lm}",
                          repo_id=paths.HF_REPO, repo_type="dataset", allow_patterns=LM_FILES)
        print(f"uploaded {lm}")
    print(f"https://huggingface.co/datasets/{paths.HF_REPO}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["fetch", "upload"])
    ap.add_argument("--lm", action="store_true", help=f"fetch: also download the baseline LM ({BASELINE_LM})")
    ap.add_argument("--all-lms", action="store_true", help=f"fetch: all LMs ({', '.join(ALL_LMS)})")
    args = ap.parse_args()
    if args.action == "upload":
        upload(ALL_LMS)
    else:
        fetch(ALL_LMS if args.all_lms else [BASELINE_LM] if args.lm else [])


if __name__ == "__main__":
    main()
