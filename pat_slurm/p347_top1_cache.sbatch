#!/bin/bash
# PAT-347: checks + FreshCast top-1 / r / Rbar cache for one dataset (H = 96). usage: sbatch pat_slurm/p347_top1_cache.sbatch DATASET [TRAIN_STRIDE] [H]
#SBATCH --job-name=p347cache
#SBATCH --output=pat_logs/p347/top1_cache_%x_%j.txt
#SBATCH --partition=gpu_long
#SBATCH --gres=gpu:a6000:1
#SBATCH --exclude=elm11,elm12,elm13,elm14,elm15,elm21,elm22,elm23,elm24,elm25,elm26,elm41,elm42,elm53,elm54,elm55,elm65,elm74
#SBATCH --cpus-per-task=4
#SBATCH --mem=120G
#SBATCH --time=0-06:00:00
cd /project/nlp-work5/hongyu-s/state_path_attn/OpenLTM_pat347
export PYTHONPATH=/project/nlp-work5/hongyu-s/state_path_attn/_pylib:$PYTHONPATH
export PATH=/cl/work5/hongyu-s/conda/envs/mamba_iso/bin:$PATH
echo "commit $(git rev-parse --short HEAD) data $1 stride ${2:-1} H ${3:-96} host $(hostname)"
O=pat347/top1/$1_top1.npz; [ "${3:-96}" != 96 ] && O=pat347/top1/$1_top1_H$3.npz
python -u -m pat347.top1_cache $1 $O ${2:-1} ${3:-96}
