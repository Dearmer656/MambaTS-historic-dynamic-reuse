#!/bin/bash
# PAT-347 P1 input check (ridge / MLP, ETTm1). usage: sbatch pat_slurm/p347_p0.sbatch [H]
#SBATCH --job-name=p347p1
#SBATCH --output=pat_logs/p347/p1_%j.txt
#SBATCH --partition=gpu_long
#SBATCH --gres=gpu:a6000:1
#SBATCH --exclude=elm11,elm12,elm13,elm14,elm15,elm21,elm22,elm23,elm24,elm25,elm26,elm41,elm42,elm53,elm54,elm55,elm65,elm74
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=1-00:00:00
cd /project/nlp-work5/hongyu-s/state_path_attn/OpenLTM_pat347
export PYTHONPATH=/project/nlp-work5/hongyu-s/state_path_attn/_pylib:$PYTHONPATH
export PATH=/cl/work5/hongyu-s/conda/envs/mamba_iso/bin:$PATH
echo "commit $(git rev-parse --short HEAD) H $* host $(hostname)"
python -u -m pat347.p1_inputs "$@"
