#!/bin/bash
# PAT-347: official FreshCast on frozen iTransformer L96 (PAT-315 checkpoints), all H. usage: sbatch pat_slurm/p347_fc_itr.sbatch CODE SEED ["H LIST"] [OUT_SUBDIR]
#SBATCH --job-name=p347itr
#SBATCH --output=pat_logs/p347/fc_itr_%j.txt
#SBATCH --partition=gpu_long
#SBATCH --gres=gpu:p6000:1
#SBATCH --exclude=elm11,elm12,elm13,elm14,elm15,elm21,elm22,elm23,elm24,elm25,elm26,elm41,elm42,elm53,elm54,elm55,elm65,elm74
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
W=/project/nlp-work5/hongyu-s/state_path_attn/OpenLTM_pat347
cd /project/nlp-work5/hongyu-s/state_path_attn/MambaTS-pytorch
export PYTHONPATH=/project/nlp-work5/hongyu-s/state_path_attn/_pylib:$PYTHONPATH
export PATH=/cl/work5/hongyu-s/conda/envs/mamba_iso/bin:$PATH
echo "commit $(git -C $W rev-parse --short HEAD) code $1 seed $2 host $(hostname)"
for H in ${3:-96 192 336 720}; do ITR_L=96 ITR_H=$H python -u $W/pat347/fc_eval_itr.py $1 $2 $W/pat347/fc $W/pat347/fc/${4:-eval}; done
