#!/bin/bash
# PAT-347 step 1: top-1 FreshCast + causal Timer-XL encoder, ETTm1. usage: sbatch pat_slurm/p347_top1.sbatch ARM POS [VARIANT top1|r|rx] [DATASET] [OUT_DIR] [cross]  (arms full/vonly, pos path/rope)
#SBATCH --job-name=p347t1
#SBATCH --output=pat_logs/p347/top1_%x_%j.txt
#SBATCH --partition=gpu_long
#SBATCH --gres=gpu:a6000:1
#SBATCH --exclude=elm11,elm12,elm13,elm14,elm15,elm21,elm22,elm23,elm24,elm25,elm26,elm41,elm42,elm53,elm54,elm55,elm65,elm74
#SBATCH --cpus-per-task=4
#SBATCH --mem=120G
#SBATCH --time=1-00:00:00
cd /project/nlp-work5/hongyu-s/state_path_attn/OpenLTM_pat347
export PYTHONPATH=/project/nlp-work5/hongyu-s/state_path_attn/_pylib:$PYTHONPATH
export PATH=/cl/work5/hongyu-s/conda/envs/mamba_iso/bin:$PATH
echo "commit $(git rev-parse --short HEAD) arm $1 pos $2 variant ${3:-top1} data ${4:-ETTm1} host $(hostname)"
python -u -m pat347.top1_train pat347/top1/${4:-ETTm1}_top1.npz $1 $2 ${5:-pat347/top1/out} ${3:-top1} ${6:-}
