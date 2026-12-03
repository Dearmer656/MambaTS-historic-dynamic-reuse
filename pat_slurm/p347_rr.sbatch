#!/bin/bash
# PAT-347 path reranking (comment 75d2b684 / review 5a655331 / registration a851e8e1). usage: sbatch pat_slurm/p347_rr.sbatch MODE [DATASET] [smoke]
#   MODE = test (pat347.test_rr) | run (pat347.rr DATASET [smoke])
#SBATCH --job-name=p347rr
#SBATCH --output=pat_logs/p347/rr_%x_%j.txt
#SBATCH --partition=gpu_long
#SBATCH --gres=gpu:a6000:1
#SBATCH --exclude=elm11,elm12,elm13,elm14,elm15,elm21,elm22,elm23,elm24,elm25,elm26,elm41,elm42,elm53,elm54,elm55,elm65,elm74
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=1-00:00:00
cd /project/nlp-work5/hongyu-s/state_path_attn/OpenLTM_pat347
export PYTHONPATH=/project/nlp-work5/hongyu-s/state_path_attn/_pylib:$PYTHONPATH
export PATH=/cl/work5/hongyu-s/conda/envs/mamba_iso/bin:$PATH
echo "commit $(git rev-parse --short HEAD) args $* host $(hostname) $(date)"
case $1 in
  test) python -u -m pat347.test_rr ;;
  uctest) python -u -m pat347.test_uc ;;
  uc)   python -u -m pat347.uc "${@:2}" ;;
  run)  python -u -m pat347.rr "${@:2}" ;;
esac
