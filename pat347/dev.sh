#!/bin/bash
# run a command inside the held dev allocation: pat347/dev.sh JOBID cmd...
J=$1; shift
srun --jobid=$J --overlap --gres=gpu:a6000:1 bash -c "cd /project/nlp-work5/hongyu-s/state_path_attn/OpenLTM_pat347; export PYTHONPATH=/project/nlp-work5/hongyu-s/state_path_attn/_pylib:\$PYTHONPATH; export PATH=/cl/work5/hongyu-s/conda/envs/mamba_iso/bin:\$PATH; $*"
