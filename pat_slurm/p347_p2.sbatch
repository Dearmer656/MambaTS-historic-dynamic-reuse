#!/bin/bash
# PAT-347 P2 Lorenz (comment 280fb718), CPU. usage: sbatch pat_slurm/p347_p2.sbatch STAGE [ARGS]
#   STAGE = audit | confirm (miniconda numpy, same as gate 1) | prep | smoke | run KIND SEED | report (mamba_iso torch)
#SBATCH --job-name=p347p2
#SBATCH --output=pat_logs/p347/p2_%x_%j.txt
#SBATCH --partition=cpu_long
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
cd /project/nlp-work5/hongyu-s/state_path_attn/OpenLTM_pat347
echo "commit $(git rev-parse --short HEAD) stage $* host $(hostname) $(date)"
S=$1; shift
case $S in
  direct)  export PYTHONPATH=/project/nlp-work5/hongyu-s/state_path_attn/_pylib:$PYTHONPATH; /cl/work5/hongyu-s/conda/envs/mamba_iso/bin/python -u -m pat347.p2_direct "$@" ;;
  taskA)   /home/is/hongyu-s/miniconda3/bin/python3 -u pat347/p2_taskA.py ;;
  audit)   /home/is/hongyu-s/miniconda3/bin/python3 -u pat347/p2_tail_audit.py ;;
  confirm) /home/is/hongyu-s/miniconda3/bin/python3 -u pat347/p2_short_confirm.py ;;
  *)       export PYTHONPATH=/project/nlp-work5/hongyu-s/state_path_attn/_pylib:$PYTHONPATH
           /cl/work5/hongyu-s/conda/envs/mamba_iso/bin/python -u -m pat347.p2_lorenz_learn $S "$@" ;;
esac
