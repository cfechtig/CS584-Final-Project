#!/bin/bash
# One-time setup on the LOGIN node (needs internet), from the project root:
#   bash sbatch/lm_setup.sh
# Installs the decoder, downloads the LibriSpeech pruned 3-gram LM (~34 MB gz), builds the lexicon.
set -euo pipefail
source venv/bin/activate
pip install -q flashlight-text cmudict

mkdir -p lm
if [ ! -f lm/lm.arpa ]; then
    curl -fL -o lm/lm.arpa.gz https://www.openslr.org/resources/11/3-gram.pruned.1e-7.arpa.gz
    gunzip -f lm/lm.arpa.gz
fi
python build_lexicon.py --arpa lm/lm.arpa --out lm/lexicon.txt

ls cache/kill_random_n*.npy cache/corrupt_random_n*.npy > lm_jobs.txt
echo "$(wc -l < lm_jobs.txt) cache files listed in lm_jobs.txt"
echo "Smoke test:  python lm_sweep.py cache/kill_random_n0_s0.npy --out results/lm/smoke.csv --limit 50 --workers 4"
echo "Full sweep:  sbatch --array=1-$(wc -l < lm_jobs.txt) sbatch/lm.sbatch"
