#!/bin/bash
#SBATCH --job-name=lm5
#SBATCH --partition=bigmem
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=logs/lm5_%A_%a.out
#SBATCH --error=logs/lm5_%A_%a.err

# 5-gram rerun. Same sweep as lm.sbatch, different LM; results go to results/lm5/.
#   sbatch --array=1-$(wc -l < lm_jobs.txt) sbatch/lm5.sbatch
#   python lm_summary.py --res results/lm5 --fig figures/lm5
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source sbatch/_env.sh

CACHE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" lm_jobs.txt)
TAG=$(basename "$CACHE" .npy)
mkdir -p results/lm5
python -u lm_sweep.py "$CACHE" --lm lm/en_5gram.arpa --lexicon lm/lexicon5.txt --out "results/lm5/${TAG}.csv"
