#!/bin/bash
# PAT-347 real-world candidate-level deviation transport (comment 021a089f). usage: sbatch pat_slurm/p347_ct.sbatch DATASET ARM SEED [smoke]
#   ARM = test (runs pat347.test_ct) | report | audit | any CT arm
#SBATCH --job-name=p347ct
#SBATCH --output=pat_logs/p347/ct_%x_%j.txt
#SBATCH --partition=gpu_long
#SBATCH --gres=gpu:a6000:1
#SBATCH --exclude=elm11,elm12,elm13,elm14,elm15,elm21,elm22,elm23,elm24,elm25,elm26,elm41,elm42,elm53,elm54,elm55,elm65,elm74
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=1-12:00:00
cd /project/nlp-work5/hongyu-s/state_path_attn/OpenLTM_pat347
export PYTHONPATH=/project/nlp-work5/hongyu-s/state_path_attn/_pylib:$PYTHONPATH
export PATH=/cl/work5/hongyu-s/conda/envs/mamba_iso/bin:$PATH
echo "commit $(git rev-parse --short HEAD) args $* host $(hostname) $(date)"
case $2 in
  test)   python -u -m pat347.test_ct ;;
  audit)  python -u -m pat347.ct_audit "$1" ;;
  *)      python -u -m pat347.ct_train "$@" ;;
esac
